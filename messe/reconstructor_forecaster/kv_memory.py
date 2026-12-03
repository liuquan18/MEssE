"""kNN key/value memory of one local attention block (Wu et al. 2022, Memorizing Transformers).

After each update the block's own-cell keys and values of the live window are stored, one entry
per sample step, stamped with the window's last context time; they keep the weights that wrote
them. Only window 0 of a batch reads the memory: the live window in training, the forecast written
to ICON in prediction. Replayed windows get the local attention alone, since the entries before
their context were written by weights up to the replay span old. Window 0 reads the entries stamped
within ``span`` seconds before its first context step, never its own context or its future: per
cell and head the ``topk`` most similar keys (cosine, the paper's answer to stale keys) of the
cells of its attention window. The result is mixed into the block's local attention through one
gate per head, g·V_m + (1 - g)·V_c. The search runs without gradient; only the chosen entries are
scored again with it.
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from fieldspacenn.src.modules.transformer.transformer_base import safe_scaled_dot_product_attention


class KVMemory:
    """The last ``size`` stored steps, oldest overwritten first. The first
    ``skip`` steps offered to :meth:`write` are not stored. ``window``:
    (cells, w) the cells of each cell's attention window, itself first; a
    missing neighbour repeats the cell itself and is not searched."""

    def __init__(self, size: int, span: float, topk: int, window: torch.Tensor, skip: int = 0):
        self.size, self.span, self.topk, self.skip = size, span, topk, skip
        self.window = window
        self.searched = torch.ones_like(window, dtype=torch.bool)
        self.searched[:, 1:] = window[:, 1:] != window[:, :1]
        self.keys = self.values = None  # (size, heads, cells, channels), allocated at the first write
        self.seconds = None  # (size,) stamps; NaN for an empty slot
        self.n_offered = 0
        self._next = 0

    def state_dict(self) -> dict:
        """The stored entries and counters, on the CPU; the span is set by the trainer."""
        stored = {name: getattr(self, name) for name in ("keys", "values", "seconds")}
        return {
            **{name: None if t is None else t.cpu() for name, t in stored.items()},
            "n_offered": self.n_offered,
            "next": self._next,
        }

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        for name in ("keys", "values", "seconds"):
            setattr(self, name, None if state[name] is None else state[name].to(device))
        self.n_offered, self._next = state["n_offered"], state["next"]

    def write(self, k: torch.Tensor, v: torch.Tensor, seconds: float) -> None:
        """Store the own-cell keys and values (heads, cells, channels) of the
        window whose last context step is at ``seconds``. Keys are stored
        normalized."""
        self.n_offered += 1
        if self.n_offered <= self.skip:
            return
        if self.keys is None:
            self.keys = k.new_zeros((self.size, *k.shape))
            self.values = v.new_zeros((self.size, *v.shape))
            self.seconds = torch.full((self.size,), float("nan"), dtype=torch.float64, device=k.device)
        self.keys[self._next], self.values[self._next] = F.normalize(k.detach(), dim=-1), v.detach()
        self.seconds[self._next] = seconds
        self._next = (self._next + 1) % self.size

    def visible(self, first_seconds: float) -> torch.Tensor:
        """Slots a window whose first context step is at ``first_seconds``
        may read (NaN, an empty slot, compares false)."""
        return (self.seconds < first_seconds) & (self.seconds >= first_seconds - self.span)

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        times: Sequence[float],
        gate: torch.Tensor,
        log_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The block's attention, with the memory for window 0 only. ``q``:
        (windows · cells, heads, 1, channels), ``k``, ``v``: (windows · cells,
        heads, w, channels), FieldSpaceNN's local layout; ``times``: window 0's
        valid times, context steps then forecast; ``gate``, ``log_scale``:
        (heads,). Returns the output like ``q`` and, for the log, the age in
        hours of window 0's retrieved entries before its forecast time,
        attention-weighted, per (head, cell); ``None`` if it has no visible
        entry."""
        local = safe_scaled_dot_product_attention(q, k, v)
        (cells, w), heads = self.window.shape, q.shape[1]
        g = torch.sigmoid(gate)[None, :, None]
        scale = log_scale.exp()[None, :, None]
        slots = torch.zeros(0, dtype=torch.long) if self.keys is None else torch.nonzero(self.visible(times[0]))[:, 0]
        if not len(slots):  # the gate and scale stay in the graph, with zero gradient (DDP)
            return local + 0.0 * (g + scale).sum(), None
        query = F.normalize(q[:cells, :, 0], dim=-1)  # (cells, heads, channels)
        keys, values = self.keys[slots], self.values[slots]  # (slots, heads, cells, channels)
        with torch.no_grad():  # cosine of every visible entry of every window cell, (cells, heads, slots, w)
            scores = torch.stack(
                [torch.einsum("nhc,shnc->nhs", query, keys[:, :, self.window[:, j]]) for j in range(w)], dim=-1
            )
            scores.masked_fill_(~self.searched[:, None, None, :], float("-inf"))
            pick = scores.flatten(2).topk(min(self.topk, len(slots) * w), dim=-1).indices  # (cells, heads, topk)
        slot, cell = pick // w, self.window.gather(1, (pick % w).flatten(1)).view(pick.shape)
        head = torch.arange(heads, device=q.device)[None, :, None]
        chosen = torch.isfinite(scores.flatten(2).gather(-1, pick))  # fewer searched entries than topk
        logits = scale * torch.einsum("nhc,nhkc->nhk", query, keys[slot, head, cell])
        weights = logits.masked_fill(~chosen, float("-inf")).softmax(dim=-1)
        memory = torch.einsum("nhk,nhkc->nhc", weights, values[slot, head, cell])
        live = g * memory + (1 - g) * local[:cells, :, 0]
        hours = ((times[-1] - self.seconds[slots]) / 3600.0).to(weights.dtype)
        age = (weights.detach() * hours[slot]).sum(dim=-1).T  # (heads, cells)
        return torch.cat([live[:, :, None], local[cells:]]), age
