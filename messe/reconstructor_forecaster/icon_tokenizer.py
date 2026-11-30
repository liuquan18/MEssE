"""The ICON cells of a rank <-> the multi-scale fields of its model patch, the input that
FieldSpaceNN's datasets make with `encode_zooms`.

A token is one backbone cell (e.g. R2B4) with all its finer cell residuals. It goes to the rank that
owns most of its finest cells in ICON's decomposition. A rank's patch is its tokens, then
(``ghost_rings``) the other ranks' tokens that touch them, each in ML order::

    owned ICON cells --gather--> patch field (n_cells, k) --split--> levels {zoom: (1, 1, 1, n_zoom, k, 1)}
    owned ICON cells <--scatter-- patch field             <--join--- levels
                                  patch forcings --means--> {zoom: (1, 1, n_zoom, k)}
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from fieldspacenn.src.modules.grids.grid_utils import decode_zooms, encode_zooms, to_zoom

from messe.common_utils.icon_data import OwnedCells
from messe.common_utils.nested_grid import ghost_cells, patch_mgrid
from messe.common_utils.redistribution import Redistribution

Levels = dict[int, torch.Tensor]  # {zoom: (b, v=1, t, n_zoom, d=nlev, f)}, FieldSpaceNN's layout
Forcings = dict[int, torch.Tensor]  # {zoom: (b, t, n_zoom, n_forcings)}; {} without forcings


def sample_configs(n_past: int, n_future: int, zooms: Sequence[int]) -> dict[int, dict]:
    """FieldSpaceNN's sample configs: the whole patch, ``n_past`` + ``n_future`` time steps."""
    conf = {"n_past_ts": n_past, "n_future_ts": n_future, "zoom_patch_sample": -1, "mask_n_last_ts": n_future}
    return {zoom: dict(conf) for zoom in zooms}


def split_levels(field: torch.Tensor, zooms: Sequence[int]) -> Levels:
    """(n_fine, k) -> backbone mean and one zero-mean residual per finer zoom (coarsest first)."""
    x = field.reshape(1, 1, 1, field.shape[0], -1, 1).clone()  # encode_zooms works in place
    return encode_zooms({z: to_zoom(x, zooms[-1], z)[0] for z in zooms}, sample_configs(1, 0, zooms), None)


def join_levels(levels: Levels, zooms: Sequence[int]) -> torch.Tensor:
    """Inverse of `split_levels`."""
    x = decode_zooms(dict(levels), sample_configs(1, 0, zooms), zooms[-1])[zooms[-1]]
    return x.reshape(-1, x.shape[-2])


def level_means(values: torch.Tensor, zooms: Sequence[int]) -> Forcings:
    """(n_fine, k) -> the means over each zoom's cells; {} for k = 0."""
    if not values.shape[1]:
        return {}
    h = values[None, None, :, None]  # to_zoom's (b, t, n, d, f)
    return {z: to_zoom(h, zooms[-1], z)[0][:, :, :, 0] for z in zooms}


def _token_owner(comm, token_of_owned_cells: np.ndarray, n_tokens: int) -> np.ndarray:
    """Collective: the rank of every token, the one owning most of its finest cells."""
    counts = np.empty((comm.Get_size(), n_tokens), dtype=np.int64)
    comm.Allgather(np.bincount(token_of_owned_cells, minlength=n_tokens), counts)
    return counts.argmax(axis=0)


@dataclass(frozen=True)
class IconTokenizer:
    levels: list[int]  # R2B levels, backbone first; the last is ICON's grid
    mgrids: list[dict]  # the patch, on every level from the backbone to the finest
    n_owned_tokens: int  # the patch's own tokens come first, then the ghost tokens
    to_patch: Redistribution
    to_icon: Redistribution
    tokens_per_rank: np.ndarray

    @classmethod
    def build(cls, comm, icon_cells: OwnedCells, ml_grid: list[dict], levels: Sequence[int], ghost_rings: bool):
        """Collective. ``ml_grid``: `build_ml_grid` of the globe for ``levels``."""
        n_cells = len(ml_grid[-1]["file_index"])
        if comm.allreduce(len(icon_cells.ids)) != n_cells:
            raise ValueError(f"the ML grid has {n_cells} cells at R2B{levels[-1]}, ICON's grid does not")
        refinement = 4 ** (levels[-1] - levels[0])
        owned_ml_ids = np.argsort(ml_grid[-1]["file_index"].numpy())[icon_cells.ids]
        owner = _token_owner(comm, owned_ml_ids // refinement, len(ml_grid[0]["file_index"]))
        tokens = np.flatnonzero(owner == comm.Get_rank())
        n_owned_tokens = len(tokens)
        if ghost_rings:
            tokens = np.concatenate([tokens, ghost_cells(tokens, ml_grid[0]["adjc"].numpy())])
        patch_ml_ids = (tokens[:, None] * refinement + np.arange(refinement)).ravel()
        owned_patch_ids = patch_ml_ids[: n_owned_tokens * refinement]
        device = icon_cells.idx.device
        return cls(
            levels=list(levels),
            mgrids=patch_mgrid(ml_grid, torch.from_numpy(tokens)),
            n_owned_tokens=n_owned_tokens,
            to_patch=Redistribution.build(comm, have=owned_ml_ids, need=patch_ml_ids, n_cells=n_cells, device=device),
            to_icon=Redistribution.build(comm, have=owned_patch_ids, need=owned_ml_ids, n_cells=n_cells, device=device),
            tokens_per_rank=np.bincount(owner, minlength=comm.Get_size()),
        )

    @property
    def zooms(self) -> list[int]:
        return [level - self.levels[0] for level in self.levels]

    @property
    def refinement(self) -> int:
        """Finest cells per token."""
        return 4 ** (self.levels[-1] - self.levels[0])

    @property
    def n_cells(self) -> int:
        return len(self.mgrids[-1]["file_index"])

    @property
    def n_owned_cells(self) -> int:
        return self.n_owned_tokens * self.refinement

    @property
    def icon_ids(self) -> np.ndarray:
        """The ICON id of every cell of the patch."""
        return self.mgrids[-1]["file_index"].numpy()

    def gather(self, owned: torch.Tensor) -> torch.Tensor:
        """Collective: the values of the owned ICON cells (`OwnedCells.read`) -> the patch field."""
        return self.to_patch.exchange(owned)

    def scatter(self, field: torch.Tensor) -> torch.Tensor:
        """Collective: the patch field -> the values of the owned ICON cells (`OwnedCells.write`)."""
        return self.to_icon.exchange(field[: self.n_owned_cells])

    def split(self, field: torch.Tensor) -> Levels:
        return split_levels(field, self.zooms)

    def join(self, levels: Levels) -> torch.Tensor:
        return join_levels(levels, self.zooms)

    def means(self, values: torch.Tensor) -> Forcings:
        return level_means(values, self.zooms)

    def per_cell(self, token_values: torch.Tensor) -> torch.Tensor:
        """(n_tokens, k) -> (n_cells, k): every cell takes its token's values."""
        return token_values.repeat_interleave(self.refinement, dim=0)

    def summary(self) -> list[str]:
        rank, per, r = self.to_patch.comm.Get_rank(), self.tokens_per_rank, self.refinement
        from_others = np.delete(self.to_patch.recv_counts, rank)
        back_from_others = np.delete(self.to_icon.recv_counts, rank)
        return [
            f"patches: R2B{self.levels[0]} backbone cells per rank {per.min()}-{per.max()}, "
            f"R2B{self.levels[-1]} cells {per.min() * r}-{per.max() * r}; "
            f"rank {rank} has {len(self.mgrids[0]['file_index']) - self.n_owned_tokens} ghost backbone cells",
            f"cell exchange, rank {rank}: {int(from_others.sum())} of its {self.n_cells} patch cells come from "
            f"{np.count_nonzero(from_others)} other ranks, {int(back_from_others.sum())} of its "
            f"{int(self.to_icon.recv_counts.sum())} ICON cells come back from other patches",
        ]
