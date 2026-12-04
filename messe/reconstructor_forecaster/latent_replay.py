"""Latent replay for the forecaster, against forgetting earlier weather on a correlated stream: stored
windows of frozen latents, drawn at random into each update's batch. The unit stored, kept and drawn is a
chunk of n_context + 1 consecutive sample steps, one whole window. Stored latents are not re-encoded; the
span bounds how stale they are."""

import math
from collections import deque
from typing import NamedTuple

import torch

from messe.common_utils.training import linear_ramp
from messe.reconstructor_forecaster.config import ReplayConfig, sample_steps
from messe.reconstructor_forecaster.icon_tokenizer import ForcingLevels, Levels

GOLDEN = (math.sqrt(5) - 1) / 2


class Window(NamedTuple):
    """One forecaster training sample; a batch after `stack_windows`."""

    context: Levels  # c̄_{t-H} .. c̄_{t-1}
    target: Levels  # c̄_t
    forcings: ForcingLevels  # of the context steps, then of the target step
    seconds: list  # valid times of the context steps, then of the target; one row per window in a batch


def stack_windows(windows: list[Window]) -> Window:
    def cat(field):
        return {z: torch.cat([getattr(w, field)[z] for w in windows]) for z in getattr(windows[0], field)}

    return Window(cat("context"), cat("target"), cat("forcings"), [w.seconds for w in windows])


def append_slot(forcings: ForcingLevels, slot: ForcingLevels) -> ForcingLevels:
    return {z: torch.cat([f, slot[z]], dim=1) for z, f in forcings.items()}


def _moved(levels: dict, device) -> dict:
    return {z: t.to(device) for z, t in levels.items()}


def _window_on(window, device) -> Window:
    context, target, forcings, seconds = window
    return Window(_moved(context, device), _moved(target, device), _moved(forcings, device), seconds)


class ReplayBuffer:
    """The live context, the newest ``n_context`` sample steps, and the stored chunks. Chunk k holds the
    window of sample steps k·L .. k·L + n_context (L = n_context + 1, steps counted from the first append):
    context, then target. It is stored when its last step arrives, from the live context and that step.

    Chunk k is kept while
      - it starts after the first ``skip`` steps, encoded before the reconstructor had trained;
      - its target is among the last ``span()`` steps: ``size`` until ``span_start`` appends, then growing
        linearly to ``final_span`` over ``span_ramp`` appends;
      - (k·golden) mod 1 < size / span.
    So the buffer holds about size // L chunks, as many latents as ``size`` steps: back to back at first,
    then ever further apart. The golden ratio's multiples mod 1 (a Weyl sequence) spread the kept chunks
    evenly over the span at any fraction, and a smaller fraction keeps a subset of a larger one, so
    thinning only ever drops chunks that are no longer wanted."""

    def __init__(
        self,
        n_context: int,
        size: int,
        batch: int,
        generator: torch.Generator,
        skip: int,
        final_span: int,
        span_start: int,
        span_ramp: int,
    ):
        self.n_context, self.size, self.batch, self.skip = n_context, size, batch, skip
        self.final_span, self.span_start, self.span_ramp = final_span, span_start, span_ramp
        self.live = deque(maxlen=n_context)  # (seconds, latent, forcings), oldest first
        self.chunks: dict[int, Window] = {}  # by chunk number, oldest first
        self.n_appended = 0
        self._rng = generator

    @classmethod
    def of(cls, config: ReplayConfig, n_context: int, sample_seconds: float, generator: torch.Generator):
        steps = lambda seconds: sample_steps(seconds, sample_seconds)  # noqa: E731
        return cls(
            n_context,
            steps(config.seconds),
            config.batch,
            generator,
            skip=steps(config.skip_seconds),
            final_span=steps(config.span_seconds),
            span_start=steps(config.span_start_seconds),
            span_ramp=steps(config.span_warmup_seconds),
        )

    def describe(self) -> str:
        length = self.n_context + 1
        return (
            f"latent replay: keeps {self.size // length} chunks of {length} sample steps (one window each), as "
            f"many latents as {self.size} sample steps; their targets lie in the last {self.size} sample steps, "
            f"a span that grows linearly to {self.final_span} over {self.span_ramp} sample steps from "
            f"{self.span_start} sample steps after the dry run, with the chunks spread evenly over it; draws "
            f"{self.batch} per update; chunks touching the first {self.skip} sample steps after the dry run are "
            f"never stored"
        )

    def state_dict(self) -> dict:
        """Everything to go on after a restart, on the CPU."""
        return {
            "live": [(seconds, _moved(latent, "cpu"), _moved(forcings, "cpu")) for seconds, latent, forcings in self.live],
            "chunks": [(k, tuple(_window_on(chunk, "cpu"))) for k, chunk in self.chunks.items()],
            "n_appended": self.n_appended,
            "rng": self._rng.get_state(),
        }

    def load_state_dict(self, state: dict, device: torch.device) -> None:
        self.live.clear()
        self.live.extend((s, _moved(latent, device), _moved(f, device)) for s, latent, f in state["live"])
        self.chunks = {k: _window_on(chunk, device) for k, chunk in state["chunks"]}
        self.n_appended = state["n_appended"]
        self._rng.set_state(state["rng"].cpu())

    def span(self) -> int:
        """Sample steps the chunks' targets lie in now."""
        return round(self.size + (self.final_span - self.size) * linear_ramp(self.n_appended, self.span_start, self.span_ramp))

    @property
    def context_full(self) -> bool:
        return len(self.live) == self.n_context

    @property
    def latest(self):
        """(seconds, latent, forcings) of the newest step."""
        return self.live[-1]

    def context(self):
        """Latents and forcings of the live context, stacked in time, and their valid times."""
        seconds, latents, forcings = zip(*self.live, strict=True)
        latents = {z: torch.cat([latent[z] for latent in latents], dim=2) for z in latents[0]}
        forcings = {z: torch.cat([f[z] for f in forcings], dim=1) for z in forcings[0]}
        return latents, forcings, list(seconds)

    def window(self, latent: Levels, forcings: ForcingLevels, seconds: float) -> Window:
        """The live context, then the step at ``seconds`` as the target."""
        context, context_forcings, context_seconds = self.context()
        return Window(context, latent, append_slot(context_forcings, forcings), [*context_seconds, seconds])

    def append(self, seconds: float, latent: Levels, forcings: ForcingLevels) -> None:
        """The newest step; it completes chunk k when it is step k·L + n_context."""
        k, position = divmod(self.n_appended, self.n_context + 1)
        if position == self.n_context:
            self.chunks[k] = self.window(latent, forcings, seconds)
        self.live.append((seconds, latent, forcings))
        self.n_appended += 1
        span = self.span()
        for k in [k for k in self.chunks if not self._keeps(k, span)]:
            del self.chunks[k]

    def _keeps(self, k: int, span: int) -> bool:
        first = k * (self.n_context + 1)
        target = first + self.n_context
        return first >= self.skip and target >= self.n_appended - span and (k * GOLDEN) % 1.0 < self.size / span

    def sample(self) -> list[Window]:
        """Up to ``batch`` stored chunks, at random, without replacement."""
        chunks = list(self.chunks.values())
        picks = torch.randperm(len(chunks), generator=self._rng, device="cpu")[: self.batch]
        return [chunks[i] for i in picks.tolist()]
