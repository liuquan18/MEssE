"""Training bookkeeping: per-cell statistics of the dry run, linear ramps, averages of log rows, and the
state files a run goes on from."""

import glob
import os
from collections.abc import Sequence

import torch


class RunningMeanStd:
    """Mean and std of every element over the first ``n_samples`` samples, fixed after that."""

    def __init__(self, n_samples: int, eps: float = 1e-6):
        self.n_samples, self.eps, self.count = n_samples, eps, 0
        self._sum = self._sum_sq = 0.0
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    @property
    def done(self) -> bool:
        return self.mean is not None

    def update(self, x: torch.Tensor) -> bool:
        """Adds ``x`` while the statistics are open; whether they are final."""
        if self.done:
            return True
        x = x.double()
        self._sum, self._sum_sq, self.count = self._sum + x, self._sum_sq + x * x, self.count + 1
        if self.count >= self.n_samples:
            mean = (self._sum / self.count).float()
            variance = (self._sum_sq / self.count).float() - mean * mean
            self.mean, self.std = mean, variance.clamp(min=self.eps).sqrt()
        return self.done

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def state_dict(self) -> dict:
        return {name: getattr(self, name) for name in ("count", "_sum", "_sum_sq", "mean", "std")}

    def load_state_dict(self, state: dict) -> None:
        for name, value in state.items():
            setattr(self, name, value)


def linear_ramp(count: float, start: float, length: float) -> float:
    """0 until ``count`` reaches ``start``, then linear up to 1 at ``start + length``, and 1 after."""
    return min(1.0, max(0, count - start) / max(1, length))


def mean_stats(rows: Sequence[dict]) -> dict:
    """Mean over rows with the same keys, whose values are numbers or ``{key: number}``."""
    means = {}
    for key, value in rows[0].items():
        if isinstance(value, dict):
            means[key] = {k: sum(row[key][k] for row in rows) / len(rows) for k in value}
        else:
            means[key] = sum(row[key] for row in rows) / len(rows)
    return means


def save_checkpoint(path: str, payload: dict) -> None:
    """``torch.save`` that replaces ``path`` atomically."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


class StateFiles:
    """The state of a model time, ``stamp``, in ``directory``: ``<name>_<stamp>.pt`` holds what every rank
    of ``comm`` has the same of, written by rank 0 and kept for good; ``<name>_<stamp>_rank<NNN>.pt`` holds
    each rank's own part, kept for the newest ``keep`` stamps. Stamps sort in time order."""

    def __init__(self, directory: str, name: str, comm, keep: int = 2):
        self.directory, self.name, self.comm, self.keep = directory, name, comm, keep
        self._rank = f"rank{comm.Get_rank():03d}"

    def shared_path(self, stamp: str) -> str:
        return os.path.join(self.directory, f"{self.name}_{stamp}.pt")

    def own_path(self, stamp: str) -> str:
        return os.path.join(self.directory, f"{self.name}_{stamp}_{self._rank}.pt")

    def save(self, stamp: str, shared: dict, own: dict) -> None:
        """Collective."""
        if self.comm.Get_rank() == 0:
            save_checkpoint(self.shared_path(stamp), shared)
        save_checkpoint(self.own_path(stamp), own)
        self.comm.Barrier()  # every rank's state of this stamp is complete before older ones go
        own_states = sorted(glob.glob(os.path.join(self.directory, f"{self.name}_*_{self._rank}.pt")))
        for old in own_states[: -self.keep]:
            os.remove(old)

    def load(self, stamp: str, device: torch.device) -> tuple[dict, dict]:
        """The shared and this rank's own state of ``stamp``."""
        paths = self.shared_path(stamp), self.own_path(stamp)
        return tuple(torch.load(path, map_location=device, weights_only=True) for path in paths)
