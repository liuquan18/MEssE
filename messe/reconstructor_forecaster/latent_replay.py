"""Latent replay for the forecaster: the frozen latents of the last sample steps, from which
training windows are assembled, against forgetting earlier weather on a correlated stream.
Stored latents are not re-encoded; the buffer length bounds how stale they are."""

from collections import deque
from typing import NamedTuple

import torch

from messe.reconstructor_forecaster.icon_tokenizer import Forcings, Levels


class Window(NamedTuple):
    """One forecaster training sample; a batch after `stack_windows`."""

    context: Levels  # c̄_{t-H} .. c̄_{t-1}
    target: Levels  # c̄_t
    forcings: Forcings  # of the context steps, then of the target step
    seconds: list  # valid times of the context steps, then of the target; one row per window in a batch


def stack_windows(windows: list[Window]) -> Window:
    def cat(field):
        return {z: torch.cat([getattr(w, field)[z] for w in windows]) for z in getattr(windows[0], field)}

    return Window(cat("context"), cat("target"), cat("forcings"), [w.seconds for w in windows])


def append_slot(forcings: Forcings, slot: Forcings) -> Forcings:
    return {z: torch.cat([f, slot[z]], dim=1) for z, f in forcings.items()}


def _moved(levels: dict, device) -> dict:
    return {z: t.to(device) for z, t in levels.items()}


class ReplayBuffer:
    """Frozen latents, forecaster forcings and valid times of the last ``n_context + size``
    sample steps, each stored once. The newest ``n_context`` are the live context; every older
    step is the target of a stored window. Windows touching the first ``skip`` steps, encoded
    before the reconstructor had trained, are never drawn."""

    def __init__(self, n_context: int, size: int, batch: int, generator: torch.Generator, skip: int = 0):
        self.n_context, self.batch, self.skip = n_context, batch, skip
        self.steps = deque(maxlen=n_context + size)  # (seconds, latent, forcings), oldest first
        self.n_appended = 0
        self._rng = generator

    def state_dict(self) -> dict:
        """Everything to go on after a restart, on the CPU."""
        return {
            "steps": [(seconds, _moved(latent, "cpu"), _moved(forcings, "cpu")) for seconds, latent, forcings in self.steps],
            "n_appended": self.n_appended,
            "rng": self._rng.get_state(),
        }

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        self.steps.clear()
        self.steps.extend((s, _moved(latent, device), _moved(f, device)) for s, latent, f in state["steps"])
        self.n_appended = state["n_appended"]
        self._rng.set_state(state["rng"].cpu())

    def append(self, seconds: float, latent: Levels, forcings: Forcings) -> None:
        self.steps.append((seconds, latent, forcings))
        self.n_appended += 1

    @property
    def context_full(self) -> bool:
        return len(self.steps) >= self.n_context

    @property
    def latest(self):
        return self.steps[-1]

    def context(self, end: int | None = None):
        """Latents and forcings of the ``n_context`` steps before step ``end`` (default: the
        newest), stacked in time, and their valid times."""
        end = len(self.steps) if end is None else end
        seconds, latents, forcings = zip(*(self.steps[i] for i in range(end - self.n_context, end)), strict=True)
        latents = {z: torch.cat([latent[z] for latent in latents], dim=2) for z in latents[0]}
        forcings = {z: torch.cat([f[z] for f in forcings], dim=1) for z in forcings[0]}
        return latents, forcings, list(seconds)

    def window(self, end: int) -> Window:
        """The window whose target is step ``end``."""
        context, forcings, seconds = self.context(end)
        target_seconds, target, target_forcings = self.steps[end]
        return Window(context, target, append_slot(forcings, target_forcings), [*seconds, target_seconds])

    def sample(self) -> list[Window]:
        """Up to ``batch`` stored windows, at random, without replacement."""
        n_dropped = self.n_appended - len(self.steps)
        first = max(self.n_context, self.skip + self.n_context - n_dropped)
        n_windows = len(self.steps) - first
        n = min(self.batch, n_windows)
        if n <= 0:
            return []
        ends = torch.randperm(n_windows, generator=self._rng, device="cpu")[:n] + first
        return [self.window(end) for end in ends.tolist()]
