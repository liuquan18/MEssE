"""This rank's ICON cells <-> the multi-scale fields of its model patch: the
input FieldSpaceNN's models take, as FieldSpaceNN's datasets produce it with
`encode_zooms`. Here a token is one backbone (e.g. R2B4) cell with all its
finer cells. (FieldSpaceNN's own `Tokenizer` is something else: inside the
attention blocks, it groups a token's cells into the feature axis.)

Two numberings of the same cells
--------------------------------
Both are 0-based and nested: fine cell ``c`` lies in backbone cell
``c // refinement``, ``refinement = 4 ** (fine level - backbone level)``.

- ICON grid: the grid file's order, which ICON and ComIn use. Inside a
  parent cell, the corner children come in any order.
- ML grid: the canonical order of `build_ml_grid`. Inside every backbone cell,
  position ``k`` is the same place. Its grids store the ICON id of every ML
  cell as ``file_index``.

The patch
---------
Each token goes to the rank that owns most of its fine cells in ICON's
decomposition. A rank's patch is its tokens, then (``ghost_rings``) the tokens
of other ranks that touch them, each with its fine cells in ML order.

Data flow
---------
::

    ComIn rows (ICON order, owned + halo)
      --gather-->  patch field (n_patch, nlev): the owned tokens' rows, then the ghost tokens'
      --split-->   levels {zoom: (1, 1, 1, n_zoom, nlev, 1)}: backbone mean + zero-mean residuals
      --join-->    patch field
      --scatter--> the owned tokens' rows, as values of the ICON cells this rank owns
    forcings (n_patch, n_forcings) --means--> {zoom: (1, 1, n_zoom, n_forcings)}

`gather` and `scatter` are collective (`Redistribution`). The plugin
normalizes the field between `gather` and `split`.
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from fieldspacenn.src.modules.grids.grid_utils import decode_zooms, encode_zooms, to_zoom
from messe.common_utils.nested_grid import Redistribution, ghost_cells, patch_mgrid

# {zoom: (b, v=1, t, n_zoom, d=nlev, f)}, FieldSpaceNN's layout.
Levels = Dict[int, torch.Tensor]
# {zoom: (b, t, n_zoom, n_forcings)}, the forcings at a zoom; {} without forcings.
Forcings = Dict[int, torch.Tensor]


def sample_configs(n_past: int, n_future: int, zooms: Sequence[int]) -> Dict[int, Dict]:
    """Whole patch as one sample, ``n_past`` + ``n_future`` timesteps."""
    conf = {"n_past_ts": n_past, "n_future_ts": n_future, "zoom_patch_sample": -1, "mask_n_last_ts": n_future}
    return {zoom: dict(conf) for zoom in zooms}


def split_levels(field: torch.Tensor, zooms: Sequence[int]) -> Levels:
    """(n_fine, nlev) field -> its backbone mean and one zero-mean residual per
    finer zoom. ``zooms``: coarsest first; the last is the field's."""
    x = field.reshape(1, 1, 1, field.shape[0], -1, 1).clone()  # encode_zooms works in place
    return encode_zooms({z: to_zoom(x, zooms[-1], z)[0] for z in zooms}, sample_configs(1, 0, zooms), None)


def join_levels(levels: Levels, zooms: Sequence[int]) -> torch.Tensor:
    """Inverse of `split_levels`: the (n_fine, nlev) field."""
    x = decode_zooms(dict(levels), sample_configs(1, 0, zooms), zooms[-1])[zooms[-1]]
    return x.reshape(-1, x.shape[-2])


def level_means(values: torch.Tensor, zooms: Sequence[int]) -> Forcings:
    """(n_fine, n_columns) -> their means over each zoom's cells, {} without columns."""
    if not values.shape[1]:
        return {}
    h = values[None, None, :, None]  # (1, t=1, n_fine, d=1, n_columns), to_zoom's layout
    return {z: to_zoom(h, zooms[-1], z)[0][:, :, :, 0] for z in zooms}


def _owned_icon_cells(cells, icon_id_of_ml: np.ndarray):
    """The ICON cells this rank owns: their ComIn rows (local flat id
    ``(blk-1)*nproma + (idx-1)``, Fortran order as in `extract_icon_cells`)
    and their ML ids. ComIn's ``glb_index`` is the 1-based ICON id, already 1D."""
    ml_id_of_icon = np.empty_like(icon_id_of_ml)  # the inverse table: [icon id] -> ml id
    ml_id_of_icon[icon_id_of_ml] = np.arange(len(icon_id_of_ml))
    rows = np.flatnonzero(np.ravel(np.asarray(cells.decomp_domain), order="F")[: cells.ncells] == 0)
    return rows, ml_id_of_icon[np.asarray(cells.glb_index, dtype=np.int64)[rows] - 1]


def _token_owner(comm, token_of_owned_cells: np.ndarray, n_tokens: int) -> np.ndarray:
    """Collective: the rank of every token, the one that owns most of its fine cells."""
    counts = np.empty((comm.Get_size(), n_tokens), dtype=np.int64)
    comm.Allgather(np.bincount(token_of_owned_cells, minlength=n_tokens), counts)
    return counts.argmax(axis=0)


@dataclass
class IconTokenizer:
    """This rank's patch, and the way between its fields and ICON's cells.
    Build it with :meth:`build`."""

    levels: List[int]  # R2B levels, backbone first; the last is ICON's grid
    mgrids: List[Dict]  # the patch's ML grid, every level from the backbone to the finest
    ml_ids: np.ndarray  # ML id of every patch row
    icon_ids: np.ndarray  # ICON id of every patch row
    n_owned_tokens: int  # the patch's own tokens; the rest are ghost tokens
    n_ghost_tokens: int
    owned_rows: np.ndarray  # ComIn rows of the ICON cells this rank owns: the write-back index
    to_patch: Redistribution  # those ICON cells -> patch rows
    to_icon: Redistribution  # the owned tokens' rows -> those ICON cells
    tokens_per_rank: np.ndarray
    owned_rows_on_device: torch.Tensor

    @property
    def zooms(self) -> List[int]:
        return [level - self.levels[0] for level in self.levels]

    @property
    def refinement(self) -> int:
        """Fine cells per token."""
        return 4 ** (self.levels[-1] - self.levels[0])

    @property
    def n_owned_cells(self) -> int:
        """The patch's first rows, those of its own tokens."""
        return self.n_owned_tokens * self.refinement

    @classmethod
    def build(cls, comm, icon_cells, ml_grid: List[Dict], levels: Sequence[int], ghost_rings: bool, device) -> "IconTokenizer":
        """Collective. ``cells``: ComIn's ``domain.cells`` of this rank;
        ``ml_grid``: `build_ml_grid`'s grid of the globe for ``levels``;
        ``ghost_rings``: the patch also holds the tokens of other ranks that
        touch its own."""
        n_cells = icon_cells.ncells_global
        assert len(ml_grid[-1]["coords"]) == n_cells, "finest level must be ICON's grid"
        refinement = 4 ** (levels[-1] - levels[0])
        icon_id_of_ml = ml_grid[-1]["file_index"].numpy()  # [ml id] -> icon id
        owned_rows, owned_ml = _owned_icon_cells(icon_cells, icon_id_of_ml)

        owner = _token_owner(comm, owned_ml // refinement, len(ml_grid[0]["coords"]))
        own_tokens = np.flatnonzero(owner == comm.Get_rank())
        ghosts = ghost_cells(own_tokens, ml_grid[0]["adjc"].numpy()) if ghost_rings else own_tokens[:0]
        tokens = np.concatenate([own_tokens, ghosts])
        ml_ids = (tokens[:, None] * refinement + np.arange(refinement)).ravel()
        n_owned_cells = len(own_tokens) * refinement
        return cls(
            levels=list(levels),
            mgrids=patch_mgrid(ml_grid, torch.from_numpy(tokens)),
            ml_ids=ml_ids,
            icon_ids=icon_id_of_ml[ml_ids],
            n_owned_tokens=len(own_tokens),
            n_ghost_tokens=len(ghosts),
            owned_rows=owned_rows,
            to_patch=Redistribution.build(comm, have=owned_ml, need=ml_ids, n_cells=n_cells, device=device),
            to_icon=Redistribution.build(comm, have=ml_ids[:n_owned_cells], need=owned_ml, n_cells=n_cells, device=device),
            tokens_per_rank=np.bincount(owner, minlength=comm.Get_size()),
            owned_rows_on_device=torch.as_tensor(owned_rows, device=device),
        )

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        """Collective: (n_local, nlev) values of ComIn's rows (owned + halo)
        -> the (n_patch, nlev) patch field, float32."""
        return self.to_patch.exchange(local[self.owned_rows_on_device])

    def split(self, field: torch.Tensor) -> Levels:
        return split_levels(field, self.zooms)

    def join(self, levels: Levels) -> torch.Tensor:
        return join_levels(levels, self.zooms)

    def means(self, values: torch.Tensor) -> Forcings:
        return level_means(values, self.zooms)

    def per_cell(self, token_values: torch.Tensor) -> torch.Tensor:
        """(n_tokens, k) values of the patch's tokens -> (n_patch, k): every cell takes its token's."""
        return token_values.repeat_interleave(self.refinement, dim=0)

    def scatter(self, field: torch.Tensor) -> torch.Tensor:
        """Collective: the owned tokens' rows of an (n_patch, nlev) field ->
        values of the ICON cells this rank owns, in the order of `owned_rows`."""
        return self.to_icon.exchange(field[: self.n_owned_cells])

    def summary(self) -> List[str]:
        """Log lines: the tokens per rank, and what this rank's cells cross."""
        rank, per, r = self.to_patch.comm.Get_rank(), self.tokens_per_rank, self.refinement
        from_patch, from_icon = np.delete(self.to_patch.recv_counts, rank), np.delete(self.to_icon.recv_counts, rank)
        return [
            f"patches: R2B{self.levels[0]} backbone cells per rank {per.min()}-{per.max()}, "
            f"R2B{self.levels[-1]} cells {per.min() * r}-{per.max() * r}; "
            f"rank {rank} has {self.n_ghost_tokens} ghost backbone cells",
            f"cell exchange, rank {rank}: {int(from_patch.sum())} of its {len(self.ml_ids)} patch cells come from "
            f"{np.count_nonzero(from_patch)} other ranks, {int(from_icon.sum())} of its {len(self.owned_rows)} "
            f"ICON cells come back from other patches",
        ]
