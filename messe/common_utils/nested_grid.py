"""The nested ICON grids of the model (ML grids) and the patch of one rank.

The ML grid has the cells of the MPI-M grid files (``Earth_IcosS_*.nc``, R2B3 to R2B9) in
FieldSpaceNN's canonical order: nested (the descendants of backbone cell ``b`` at ``k``
levels below are ``b * 4**k .. (b + 1) * 4**k - 1``), every backbone cell with its cells
at the same places, every cell with its 12 neighbours in the same order. Each level's
``file_index`` is the ICON id of every ML cell.
"""

import os

import numpy as np
import torch
from fieldspacenn.src.modules.grids.icon_grid import icon_canonical_mgrid

GRID_FILES = {
    3: "Earth_IcosS_0320km.nc",
    4: "Earth_IcosS_0160km.nc",
    5: "Earth_IcosS_0080km.nc",
    6: "Earth_IcosS_0040km.nc",
    7: "Earth_IcosS_0020km.nc",
    8: "Earth_IcosS_0010km.nc",
    9: "Earth_IcosS_0005km.nc",
}


def build_ml_grid(grid_dir: str, base_level: int, fine_level: int) -> list[dict]:
    """FieldSpaceNN's ``mgrids`` of the globe, one per level from ``base_level`` to
    ``fine_level``, all derived from the grid file of ``fine_level``."""
    return icon_canonical_mgrid(os.path.join(grid_dir, GRID_FILES[fine_level]), fine_level - base_level + 1)


def ghost_cells(owned: np.ndarray, touching: np.ndarray) -> np.ndarray:
    """The cells, sorted, that touch one of ``owned`` without being one of them.
    ``touching``: every cell's neighbours, the cell itself where one is missing."""
    return np.setdiff1d(touching[owned], owned)


def patch_mgrid(ml_grid: list[dict], backbone_ids: torch.Tensor) -> list[dict]:
    """The ``mgrids`` of the backbone cells ``backbone_ids``, in that order, cut from
    ``ml_grid``. A neighbour outside the patch becomes the cell itself, masked."""
    patch = []
    for zoom, grid in enumerate(ml_grid):
        ids = (backbone_ids[:, None] * 4**zoom + torch.arange(4**zoom)).flatten()
        row = torch.full((len(grid["adjc"]),), -1)
        row[ids] = torch.arange(len(ids))
        neighbour_rows = row[grid["adjc"][ids]]
        inside = (neighbour_rows >= 0) & ~grid["adjc_mask"][ids]
        cells = {key: value[ids] if torch.is_tensor(value) else value for key, value in grid.items()}
        cells.update(
            adjc=torch.where(inside, neighbour_rows, torch.arange(len(ids))[:, None]), adjc_mask=~inside, zoom=zoom
        )
        patch.append(cells)
    return patch
