"""Tests for reconstructor_forecaster/icon_tokenizer.py: ICON cells <-> the
patch's multi-scale fields."""

import types

import numpy as np
import pytest
import torch

from messe.common_utils.icon_data import OwnedCells
from messe.reconstructor_forecaster.icon_tokenizer import IconTokenizer, join_levels, level_means, split_levels
from icosahedron import icosahedral_mgrid
from thread_comm import run_ranks

ZOOMS = [0, 2, 3, 4]  # R2B levels 4, 6, 7, 8 seen from the backbone
N_TOKENS = 10
N_FINE = N_TOKENS * 4**4


def test_levels_are_backbone_mean_plus_zero_mean_residuals_and_invert_exactly():
    torch.manual_seed(0)
    x = torch.randn(N_FINE, 2)
    x_copy = x.clone()
    levels = split_levels(x, ZOOMS)
    assert torch.equal(x, x_copy)  # input untouched (encode_zooms works in place)
    assert sorted(levels) == ZOOMS
    assert torch.allclose(levels[0][0, 0, 0, :, :, 0], x.reshape(N_TOKENS, -1, 2).mean(dim=1), atol=1e-6)
    for parent, zoom in [(0, 2), (2, 3), (3, 4)]:
        residual = levels[zoom].reshape(-1, 4 ** (zoom - parent), 2)
        assert torch.allclose(residual.mean(dim=1), torch.zeros(1), atol=1e-5)
    assert torch.allclose(join_levels(levels, ZOOMS), x, atol=1e-5)


def test_level_means_are_the_means_over_each_zooms_cells():
    torch.manual_seed(1)
    h = torch.randn(N_FINE, 3)
    means = level_means(h, ZOOMS)
    assert sorted(means) == ZOOMS
    for zoom, f in means.items():
        assert f.shape == (1, 1, N_TOKENS * 4**zoom, 3)
        expected = h.reshape(N_TOKENS * 4**zoom, -1, 3).mean(dim=1)
        assert torch.allclose(f[0, 0], expected, atol=1e-6), zoom
    assert level_means(torch.zeros(N_FINE, 0), ZOOMS) == {}


def _comin_cells(owned, halo, n_global, nproma, rng):
    """ComIn's ``domain.cells`` of one rank: its owned and halo ICON cells in a shuffled local
    order, several blocks of ``nproma``. Also returns the ICON id of every local row."""
    local = rng.permutation(np.concatenate([owned, halo]))
    nblks = -(-len(local) // nproma)
    decomp = np.ones(nproma * nblks, dtype=np.int32)
    decomp[: len(local)] = np.where(np.isin(local, owned), 0, 1)
    cells = types.SimpleNamespace(
        ncells=len(local),
        ncells_global=n_global,
        decomp_domain=decomp.reshape(nproma, nblks, order="F"),
        glb_index=(local + 1).astype(np.int32),  # 1-based ICON ids
    )
    return cells, local


class ComInVariable(np.ndarray):
    """A ComIn 1.0 variable: its axes named by ``dim_semantics`` (2 nproma, 3 block, 5 level, 8 unused)."""

    dim_semantics = (2, 5, 3, 8, 8)


def comin_array(values, nproma, nblks):
    """(n_local, nlev) values of ComIn's rows as a ComIn 1.0 3D variable, (nproma, nlev, nblks, 1, 1)."""
    rows = np.full((nproma * nblks, values.shape[1]), np.nan)
    rows[: len(values)] = values
    return np.asfortranarray(rows.reshape(nblks, nproma, -1).transpose(1, 2, 0))[..., None, None].view(ComInVariable)


def test_tokenizer_moves_icon_cells_to_the_patch_in_ml_order_and_back():
    size, nlev, nproma = 3, 2, 100
    ml_grid = icosahedral_mgrid(n_zooms=3, n_levels=3)  # 80 tokens of 16 cells; ML order shuffled against ICON's
    icon_id_of_ml = ml_grid[-1]["file_index"].numpy()
    n_tokens, n_fine = len(ml_grid[0]["coords"]), len(icon_id_of_ml)
    assert not np.array_equal(icon_id_of_ml, np.arange(n_fine))
    rng = np.random.default_rng(1)
    # ICON's domains: compact groups of tokens with ragged edges (10% of the cells elsewhere).
    rank_of_icon_cell = np.repeat(np.arange(n_tokens) * size // n_tokens, 16)
    moved = rng.random(n_fine) < 0.1
    rank_of_icon_cell[moved] = rng.integers(0, size, moved.sum())
    field = rng.normal(size=(n_fine, nlev)).astype(np.float32)  # in ICON order
    ranks = []
    for r in range(size):
        owned = np.flatnonzero(rank_of_icon_cell == r)
        halo = rng.choice(np.flatnonzero(rank_of_icon_cell != r), 10, replace=False)
        cells, local = _comin_cells(owned, halo, n_fine, nproma, rng)
        values = field[local].copy()
        values[np.isin(local, halo)] = np.nan  # halo rows must never be read
        nblks = cells.decomp_domain.shape[1]
        ranks.append((cells, local, owned, comin_array(values, nproma, nblks), comin_array(np.zeros_like(values), nproma, nblks)))

    def rank_fn(comm):
        cells, _, _, array, written = ranks[comm.Get_rank()]
        icon_cells = OwnedCells.of_domain(cells, torch.device("cpu"))
        tokenizer = IconTokenizer.build(comm, icon_cells, ml_grid, [4, 5, 6], ghost_rings=True)
        patch = tokenizer.gather(icon_cells.read(array))
        icon_cells.write(written, tokenizer.scatter(patch * 10.0))
        return tokenizer, patch

    covered = []
    for (cells, local, owned, _, written), (tokenizer, patch) in zip(ranks, run_ranks(size, rank_fn)):
        assert cells.decomp_domain.shape[1] > 1  # several blocks
        assert len(tokenizer.mgrids[0]["coords"]) > tokenizer.n_owned_tokens  # ghost tokens
        assert np.array_equal(patch, field[tokenizer.icon_ids])  # owned tokens, then ghost tokens, ML order
        rows = np.asarray(written)[..., 0, 0].transpose(2, 0, 1).reshape(-1, nlev)[: len(local)]  # ComIn's rows
        is_owned = np.isin(local, owned)
        assert np.array_equal(rows[is_owned], field[local[is_owned]] * 10.0)
        assert not rows[~is_owned].any()  # nothing written to the halo
        assert all(len(g["coords"]) == tokenizer.n_cells // 4 ** (2 - z) for z, g in enumerate(tokenizer.mgrids))
        covered.append(tokenizer.icon_ids[: tokenizer.n_owned_cells])
    assert np.array_equal(np.sort(np.concatenate(covered)), np.arange(n_fine))  # every cell in one patch's own tokens


def test_tokenizer_rejects_an_ml_grid_that_is_not_icons():
    ml_grid = icosahedral_mgrid(n_zooms=2, n_levels=2)
    cells, _ = _comin_cells(np.arange(100), np.arange(100, 110), 100, 64, np.random.default_rng(0))

    def rank_fn(comm):
        return IconTokenizer.build(comm, OwnedCells.of_domain(cells, torch.device("cpu")), ml_grid, [4, 5], False)

    with pytest.raises(ValueError, match="ICON's grid does not"):
        run_ranks(1, rank_fn)
