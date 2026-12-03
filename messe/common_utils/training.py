"""Training bookkeeping: per-cell statistics of the dry run, averages of log rows, checkpoints."""

import os
from collections.abc import Sequence

import torch


class RunningMeanStd:
    """Mean and std of every element over the first ``n_samples`` samples, fixed after that."""

    def __init__(self, n_samples: int, eps: float = 1e-6):
        self.n_samples, self.eps, self.count = n_samples, eps, 0
        self._sum = self._sum_sq = None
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
        if self._sum is None:
            self._sum, self._sum_sq = torch.zeros_like(x), torch.zeros_like(x)
        self._sum += x
        self._sum_sq += x * x
        self.count += 1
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


def mean_stats(rows: Sequence[dict]) -> dict:
    """Mean over rows with the same keys, whose values are numbers or ``{level: number}``."""
    means = {}
    for key, value in rows[0].items():
        if isinstance(value, dict):
            means[key] = {level: sum(row[key][level] for row in rows) / len(rows) for level in value}
        else:
            means[key] = sum(row[key] for row in rows) / len(rows)
    return means


def save_checkpoint(path: str, payload: dict) -> None:
    """``torch.save`` that replaces ``path`` atomically."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)
