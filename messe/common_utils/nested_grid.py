"""Nested ICON grids for online FieldSpaceNN training: one model patch per GPU
rank, built from complete R2B-backbone cells.

The MPI-M grid files (``/pool/data/ICON/grids/mpim/Earth_IcosS_*.nc``, R2B3 to
R2B9, same cells as ``public/mpim/00xx/icon_grid_00xx_R02Bnn_G.nc``) are
index-nested: the parent of cell ``c`` (0-based) is cell ``c // 4`` one level
up (checked from ``parent_cell_index`` on 2026-09-17). So the level-``base + k``
descendants of backbone cell ``b`` are the contiguous ids
``b * 4**k .. (b + 1) * 4**k - 1``, which is the nested ordering FieldSpaceNN's
``encode_zooms``/``decode_zooms`` and tokenizer expect.

Cell order
----------
In the file's order the corner children of a cell come in any order, so a
position inside a backbone cell is a different place in every one of them.
The grids therefore always come from FieldSpaceNN's `icon_canonical_mgrid`:
the same nesting, but every backbone cell has its cells at the same places,
and every cell has its 12 neighbours in the same order. Each grid's
``file_index`` maps that order back to ICON's.

Patches
-------
ICON's domain decomposition ignores the hierarchy, so a backbone cell's fine
cells are usually spread over several ranks. Each backbone cell is therefore
given to the rank owning most of its fine cells, and a rank's patch is the
full descendant tree of its backbone cells (:func:`patch_mgrid`).

A patch may also hold *ghost* backbone cells (:func:`ghost_cells`): cells of
other ranks that touch one of its own. They come after the owned ones and
give the owned cells at the patch edge their neighbours.

Moving values
-------------
:class:`Redistribution` works like YAXT: each rank lists the global cell ids
it *has* and the ids it *needs*, each in the row order of its array, and the
values move from the one rank that has a cell to every rank that needs it
(``Alltoallv``). The plugins use two: ICON's owned cells to the patches, and
the patches' owned cells back to ICON. ICON's halo cells are not used. The
values stay torch tensors on the GPU and go to MPI as they are: Levante's
OpenMPI (NVHPC, UCX) is CUDA-aware, so nothing is copied to the host.
"""

import os
from dataclasses import dataclass
from typing import Dict, List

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

# GridLayer's HEALPix polar fixup (run on adjacency columns 2 and 6) crashes
# on masked entries, so those columns are never masked in grids without a
# ``grid_type`` (the tests' HEALPix-like grids); the same neighbor is still
# masked in its other tiled columns.
_POLAR_FIX_COLUMNS = [2, 6]


def build_ml_grid(grid_dir: str, base_level: int, fine_level: int) -> List[Dict]:
    """The ML grid of the whole globe: FieldSpaceNN's ``mgrids``, one entry
    per level from ``base_level`` to ``fine_level`` (coarsest first).

    Only the ICON grid file of ``fine_level`` is read (its cells and their
    vertices). FieldSpaceNN's `icon_canonical_mgrid` derives the coarser levels
    from it and puts every level in canonical order: the same nesting as the
    ICON grid, but every backbone cell has its cells at the same places, and
    every cell has its 12 neighbours in the same order. Each level's
    ``file_index`` is the ICON id of every ML cell."""
    return icon_canonical_mgrid(os.path.join(grid_dir, GRID_FILES[fine_level]), fine_level - base_level + 1)


def ghost_cells(owned: np.ndarray, touching: np.ndarray) -> np.ndarray:
    """The cells that touch one of ``owned`` without being one of them,
    sorted. ``touching``: (n_cells, k) every cell's neighbours, the cell
    itself where one is missing."""
    return np.setdiff1d(touching[owned], owned)


def patch_mgrid(ml_grid: List[Dict], backbone_ids: torch.Tensor) -> List[Dict]:
    """The patch made of ``backbone_ids``, cut from the ``ml_grid`` of the
    globe: ``mgrids`` on every level, backbone cells in the given order, each
    with its cells in nested (ML) order. Neighbors outside the patch fall back
    to the cell itself and are masked."""
    patch = []
    for zoom, grid in enumerate(ml_grid):
        ids = (backbone_ids[:, None] * 4**zoom + torch.arange(4**zoom)).flatten()
        row = torch.full((len(grid["adjc"]),), -1)  # patch row of every cell of the globe
        row[ids] = torch.arange(len(ids))
        local = row[grid["adjc"][ids]]
        inside = (local >= 0) & ~grid["adjc_mask"][ids]
        adjc_mask = ~inside
        if "grid_type" not in grid:
            adjc_mask[:, _POLAR_FIX_COLUMNS] = False
        cells = {key: value[ids] if torch.is_tensor(value) else value for key, value in grid.items()}
        cells.update(adjc=torch.where(inside, local, torch.arange(len(ids))[:, None]), adjc_mask=adjc_mask, zoom=zoom)
        patch.append(cells)
    return patch


def _offsets(counts: np.ndarray) -> List[int]:
    return [0, *np.cumsum(counts)[:-1].tolist()]


def _route(comm, columns: List[np.ndarray], dest: np.ndarray):
    """Collective: row ``i`` of every int64 array in ``columns`` goes to rank
    ``dest[i]``. Returns the received arrays, grouped by source rank (each
    group in the sender's order), and the source rank of every received row."""
    size = comm.Get_size()
    order = np.argsort(dest, kind="stable")
    send_counts = np.bincount(dest, minlength=size)
    recv_counts = np.empty_like(send_counts)
    comm.Alltoall(send_counts, recv_counts)
    received = []
    for column in columns:
        recv = np.empty(recv_counts.sum(), dtype=np.int64)
        comm.Alltoallv(
            [np.ascontiguousarray(column[order], dtype=np.int64), (send_counts, _offsets(send_counts))],
            [recv, (recv_counts, _offsets(recv_counts))],
        )
        received.append(recv)
    return received, np.repeat(np.arange(size), recv_counts)


def _rows(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Position in ``ids`` (unique) of every id in ``wanted``."""
    order = np.argsort(ids)
    return order[np.searchsorted(ids[order], wanted)]


@dataclass
class Redistribution:
    """Moves the values of cells from the ranks that have them to the ranks
    that need them, like YAXT's ``xt_redist``.

    Each rank names the cells by global id twice: ``have``, the cells whose
    values it supplies, in the row order of the array it passes to
    :meth:`exchange`; and ``need``, the cells it wants, in the row order of
    the array it gets back. Every needed cell is had by exactly one rank; any
    number of ranks may need it (ghost cells). :meth:`build` works out who
    sends what to whom (YAXT: ``xt_idxvec_new`` for both lists,
    ``xt_xmap_dist_dir_new``, ``xt_redist_p2p_new``); :meth:`exchange` moves
    the values (``xt_redist_s_exchange1``). Both are collective over ``comm``.
    """

    comm: object
    send_rows: torch.Tensor  # rows of the supplied array, grouped by the rank they go to
    send_counts: np.ndarray  # cells sent to each rank
    recv_counts: np.ndarray  # cells received from each rank
    recv_rows: torch.Tensor  # row of the returned array for every received cell

    @classmethod
    def build(cls, comm, have: np.ndarray, need: np.ndarray, n_cells: int, device) -> "Redistribution":
        """``have``, ``need``: global cell ids in ``[0, n_cells)``; ``device``:
        where the exchanged values live."""
        size = comm.Get_size()
        have, need = np.asarray(have, dtype=np.int64), np.asarray(need, dtype=np.int64)
        assert len(np.unique(need)) == len(need), "a rank needs a cell twice"

        # As in YAXT's distributed directory: rank ``id * size // n_cells`` keeps
        # track of a cell. 1. It learns which rank has the cell, ...
        (listed,), holder = _route(comm, [have], have * size // n_cells)
        assert len(np.unique(listed)) == len(listed), "a cell is had by two ranks"
        # 2. ... gets asked for it by every rank that needs it, ...
        (asked,), asker = _route(comm, [need], need * size // n_cells)
        assert np.isin(asked, listed).all(), "a needed cell is had by no rank"
        # 3. ... and passes each request on to the rank that has the cell.
        (wanted, wanted_by), _ = _route(comm, [asked, asker], holder[_rows(listed, asked)])
        order = np.lexsort((wanted, wanted_by))  # sent grouped by the asking rank, by cell id in a group
        wanted, wanted_by = wanted[order], wanted_by[order]
        # 4. The ids go to the asking ranks once, in that order, so each rank
        # knows where the values it will receive belong.
        (arrived,), source = _route(comm, [wanted], wanted_by)
        return cls(
            comm=comm,
            send_rows=torch.as_tensor(_rows(have, wanted), device=device),
            send_counts=np.bincount(wanted_by, minlength=size),
            recv_counts=np.bincount(source, minlength=size),
            recv_rows=torch.as_tensor(_rows(need, arrived), device=device),
        )

    def exchange(self, values: torch.Tensor) -> torch.Tensor:
        """(len(have), nlev) values -> (len(need), nlev), float32 on the
        exchange's device, which MPI reads and writes directly."""
        send = values[self.send_rows].float().contiguous()
        nlev = send.shape[1]
        recv = send.new_empty((int(self.recv_counts.sum()), nlev))
        if send.is_cuda:  # MPI does not wait for the CUDA stream that wrote send
            torch.cuda.current_stream(send.device).synchronize()
        self.comm.Alltoallv(
            [send, (self.send_counts * nlev, _offsets(self.send_counts * nlev))],
            [recv, (self.recv_counts * nlev, _offsets(self.recv_counts * nlev))],
        )
        needed = torch.empty_like(recv)
        needed[self.recv_rows] = recv
        return needed
