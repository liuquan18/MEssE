"""Tests for common_utils/nested_grid.py: rank patches and the cell redistribution.

Synthetic nested grids in FieldSpaceNN's ``mgrids`` format. The exchange runs
on `thread_comm`'s in-process communicator, so no MPI job is needed. The patch
built from ComIn's cells is tested in ``test_icon_tokenizer.py``.
"""

import numpy as np
import pytest
import torch

from messe.common_utils.nested_grid import Redistribution, ghost_cells, patch_mgrid
from icosahedron import icosahedral_mgrid
from thread_comm import run_ranks

N_BASE = 12  # backbone cells of the synthetic globe
CPU = torch.device("cpu")  # the exchange's device (the GPU in the plugins)


def synthetic_global_mgrid(n_levels=3):
    """FieldSpaceNN-style ``mgrids`` of a nested ring-like globe: neighbors
    c+1, c-1, c+n/2, tiled into 9 columns like `icon_neighbor_cell_index_to_adjc`."""
    mgrids = []
    for zoom in range(n_levels):
        n = N_BASE * 4**zoom
        c = torch.arange(n)
        neighbors = torch.stack([(c + 1) % n, (c - 1) % n, (c + n // 2) % n], dim=1)
        mgrids.append(
            {
                "coords": torch.stack([torch.linspace(-3, 3, n), torch.zeros(n)], dim=-1),
                "adjc": torch.cat([c[:, None], neighbors[:, [0, 1, 2, 0, 1, 2, 0, 1]]], dim=1),
                "adjc_mask": torch.zeros(n, 9, dtype=torch.bool),
                "zoom": zoom,
            }
        )
    return mgrids


def test_patch_is_the_nested_descendants_with_local_adjacency():
    global_mgrid = synthetic_global_mgrid()
    backbone = torch.tensor([2, 3, 7])
    patch = patch_mgrid(global_mgrid, backbone)
    for zoom, (grid, local) in enumerate(zip(global_mgrid, patch)):
        ids = (backbone[:, None] * 4**zoom + torch.arange(4**zoom)).flatten()
        assert torch.equal(local["coords"], grid["coords"][ids])
        global_adjc = grid["adjc"][ids]
        inside = torch.isin(global_adjc, ids)
        # Neighbors inside the patch are the global ones, renumbered to patch rows.
        assert torch.equal(ids[local["adjc"]][inside], global_adjc[inside])
        # Neighbors outside fall back to the cell itself and are masked, except
        # in the polar-fix columns 2 and 6.
        rows = torch.arange(len(ids))[:, None].expand(-1, 9)
        assert torch.equal(local["adjc"][~inside], rows[~inside])
        columns = [0, 1, 3, 4, 5, 7, 8]
        assert torch.equal(local["adjc_mask"][:, columns], ~inside[:, columns])
        assert not local["adjc_mask"][:, [2, 6]].any()


def test_redistribution_gives_every_rank_the_cells_it_needs():
    size, n_cells, nlev = 4, 200, 3
    rng = np.random.default_rng(0)
    field = rng.normal(size=(n_cells, nlev)).astype(np.float32)
    rank_of_cell = rng.integers(0, size, n_cells)
    have = [rng.permutation(np.flatnonzero(rank_of_cell == r)) for r in range(size)]
    need = [rng.choice(n_cells, 70, replace=False) for _ in range(size)]  # overlapping between ranks
    assert len(np.intersect1d(need[0], need[1])) > 0

    def rank_fn(comm):
        r = comm.Get_rank()
        redist = Redistribution.build(comm, have[r], need[r], n_cells, CPU)
        return redist.exchange(torch.from_numpy(field[have[r]]).double())

    for r, got in enumerate(run_ranks(size, rank_fn)):
        assert got.dtype == torch.float32
        assert np.array_equal(got, field[need[r]])


@pytest.mark.parametrize("problem", ["had by no rank", "had twice"])
def test_redistribution_rejects_cells_not_had_exactly_once(problem):
    size, n_cells = 2, 20
    have = [np.arange(10), np.arange(10, 20 if problem == "had twice" else 19)]
    if problem == "had twice":
        have[1] = np.append(have[1], 3)
    need = [np.arange(20), np.arange(5)]

    def rank_fn(comm):
        return Redistribution.build(comm, have[comm.Get_rank()], need[comm.Get_rank()], n_cells, CPU)

    with pytest.raises(AssertionError, match="had by"):
        run_ranks(size, rank_fn)


def test_patch_with_ghost_cells_has_every_neighbour_of_its_owned_cells():
    global_mgrid = icosahedral_mgrid(n_zooms=3, n_levels=3)  # zoom 0: 80 cells, 12 neighbours each
    touching = global_mgrid[0]["adjc"].numpy()
    owned = np.arange(20, 35)
    ghosts = ghost_cells(owned, touching)
    assert not np.isin(ghosts, owned).any() and np.array_equal(ghosts, np.unique(ghosts))
    assert set(ghosts) == set(touching[owned].ravel()) - set(owned)
    patch = patch_mgrid(global_mgrid, torch.from_numpy(np.concatenate([owned, ghosts])))
    for zoom, (grid, local) in enumerate(zip(global_mgrid, patch)):
        n_owned = len(owned) * 4**zoom
        ids = (torch.from_numpy(np.concatenate([owned, ghosts]))[:, None] * 4**zoom + torch.arange(4**zoom)).flatten()
        # Owned cells miss a neighbour only where the globe has none (5 cells at an icosahedron corner).
        assert torch.equal(local["adjc_mask"][:n_owned], grid["adjc_mask"][ids[:n_owned]])
        assert torch.equal(ids[local["adjc"][:n_owned]], grid["adjc"][ids[:n_owned]])
        assert local["adjc_mask"][n_owned:].any()  # ghost cells do miss neighbours
        assert local["grid_type"] == "icon" and torch.equal(local["file_index"], grid["file_index"][ids])
