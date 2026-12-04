"""kNN key/value memory of the forecaster's last attention block (Wu et al. 2022, Memorizing Transformers).

Each update stores the block's own-cell keys and values of the live window, one entry per sample step,
stamped with the window's last context time; they keep the weights that wrote them. Only window 0 of a
batch reads the memory: the live window in training, the forecast written to ICON in prediction.
Replayed windows get the local attention alone, since the entries before their context were written by
weights up to the replay span old. Window 0 reads the entries stamped within ``span`` seconds before its
first context step, never its own context or its future: per cell and head the ``topk`` most similar
keys (cosine, the paper's answer to stale keys) of the cells of its attention window. The result is mixed
into the block's local attention through one gate per head, g·V_m + (1 - g)·V_c. The search runs without
gradient; only the chosen entries are scored again with it.
"""

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from fieldspacenn.src.modules.transformer.transformer_base import safe_scaled_dot_product_attention

from messe.common_utils.training import linear_ramp
from messe.reconstructor_forecaster.config import MemoryConfig, sample_steps


class KVMemory(nn.Module):
    """The attention of one local block with the memory. The gate and the score scale of each head are
    parameters; the entries are this rank's own (`stream_state_dict`).

    The ring holds the last ``size`` stored steps, oldest overwritten first; the first ``skip`` steps
    offered are not stored. ``window``: (cells, w) the cells of each cell's attention window, itself
    first; a missing neighbour repeats the cell itself and is not searched. The span read grows linearly
    from ``initial_span`` to ``full_span`` seconds over the first ``span_ramp`` updates that read the
    memory (``n_reads``).
    """

    def __init__(
        self,
        window: torch.Tensor,
        heads: int,
        channels: int,
        size: int,
        skip: int,
        topk: int,
        initial_span: float,
        full_span: float,
        span_ramp: int,
    ):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(heads))
        self.log_scale = nn.Parameter(torch.full((heads,), math.log(10.0)))
        self.window, self.skip, self.topk = window, skip, topk
        self.searched = torch.ones_like(window, dtype=torch.bool)
        self.searched[:, 1:] = window[:, 1:] != window[:, :1]
        self.initial_span, self.full_span, self.span_ramp = initial_span, full_span, span_ramp
        self.keys = torch.zeros(size, heads, len(window), channels)  # stored normalized
        self.values = torch.zeros(size, heads, len(window), channels)
        self.seconds = torch.full((size,), float("nan"), dtype=torch.float64)  # NaN: an empty slot
        self.n_offered = self.n_reads = self.next = 0
        self.span = initial_span
        self.age: torch.Tensor | None = None  # of the latest training read, (heads, cells); None: nothing visible

    @classmethod
    def of(cls, config: MemoryConfig, n_context: int, sample_seconds: float, window, heads: int, channels: int):
        """The memory of ``config``. The ring holds the whole span before the live window's context."""
        steps = lambda seconds: sample_steps(seconds, sample_seconds)  # noqa: E731
        return cls(
            window,
            heads,
            channels,
            size=n_context + steps(config.seconds),
            skip=steps(config.skip_seconds),
            topk=config.topk,
            initial_span=config.initial_seconds,
            full_span=config.seconds,
            span_ramp=steps(config.span_warmup_seconds),
        )

    def describe(self) -> str:
        return (
            f"key/value memory (last forecaster block, live window and written forecast only): a ring of "
            f"{len(self.seconds)} sample steps; reads the top {self.topk} entries of each cell's "
            f"{self.window.shape[1]}-cell window, stamped within {self.initial_span:.0f} s before its context, "
            f"widened linearly to {self.full_span:.0f} s over the first {self.span_ramp} updates that read the "
            f"memory; the first {self.skip} updates are not stored"
        )

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, times: Sequence[Sequence[float]]):
        """The block's attention output, like ``q``. ``q``: (windows · cells, heads, 1, channels), ``k``,
        ``v``: (windows · cells, heads, w, channels), FieldSpaceNN's local layout; ``times``: one row of
        valid times per window, context steps then forecast. In training the span is widened first, and
        window 0's own keys and values are stored after the read."""
        if not self.training:
            return self.read(q, k, v, times[0])[0]
        self.span = self.initial_span + (self.full_span - self.initial_span) * linear_ramp(self.n_reads, 0, self.span_ramp)
        out, self.age = self.read(q, k, v, times[0])
        self.n_reads += self.age is not None
        cells = len(self.window)
        self.store(*(t[:cells, :, 0].transpose(0, 1) for t in (k, v)), times[0][-2])
        return out

    def store(self, k: torch.Tensor, v: torch.Tensor, seconds: float) -> None:
        """The keys and values (heads, cells, channels) of the window whose last context step is at ``seconds``,
        without their gradient."""
        self.n_offered += 1
        if self.n_offered <= self.skip:
            return
        self.keys[self.next], self.values[self.next] = F.normalize(k.detach(), dim=-1), v.detach()
        self.seconds[self.next] = seconds
        self.next = (self.next + 1) % len(self.seconds)

    def visible(self, first_seconds: float) -> torch.Tensor:
        """Slots a window whose first context step is at ``first_seconds`` may read (NaN compares false)."""
        return (self.seconds < first_seconds) & (self.seconds >= first_seconds - self.span)

    def read(self, q, k, v, times: Sequence[float]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The attention with the memory for window 0, whose valid times are ``times``, and, for the log,
        the age in hours of its retrieved entries before its forecast time, attention-weighted, per (head,
        cell); ``None`` if it has no visible entry."""
        local = safe_scaled_dot_product_attention(q, k, v)
        (cells, w), heads = self.window.shape, q.shape[1]
        g = torch.sigmoid(self.gate)[None, :, None]
        scale = self.log_scale.exp()[None, :, None]
        slots = torch.nonzero(self.visible(times[0]))[:, 0]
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

    @torch.no_grad()
    def stats(self, n_owned: int) -> dict:
        """For the log: the mean gate and score scale, the age of the latest training read over the first
        ``n_owned`` cells (0 without a read), and its span in hours."""
        return {
            "gate": float(torch.sigmoid(self.gate).mean()),
            "scale": float(self.log_scale.exp().mean()),
            "age_h": 0.0 if self.age is None else float(self.age[:, :n_owned].mean()),
            "span_h": self.span / 3600.0,
        }

    def stream_state_dict(self) -> dict:
        """The entries and counters, on the CPU; the span follows from ``n_reads``."""
        return {
            "keys": self.keys.cpu(),
            "values": self.values.cpu(),
            "seconds": self.seconds.cpu(),
            "n_offered": self.n_offered,
            "n_reads": self.n_reads,
            "next": self.next,
        }

    def load_stream_state_dict(self, state: dict, device: torch.device) -> None:
        self.keys, self.values, self.seconds = (state[name].to(device) for name in ("keys", "values", "seconds"))
        self.n_offered, self.n_reads, self.next = state["n_offered"], state["n_reads"], state["next"]
