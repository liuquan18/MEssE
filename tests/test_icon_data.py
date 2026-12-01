"""Tests for messe.common_utils.icon_data: the cells a rank owns in ComIn's arrays, and ICON's clock."""

import datetime
import types

import numpy as np
import pytest
import torch

from messe.common_utils.icon_data import OwnedCells, parse_icon_datetime, sample_interval

CPU = torch.device("cpu")


def test_parse_icon_datetime():
    assert parse_icon_datetime("2026-09-10T12:34:56.789") == datetime.datetime(
        2026, 9, 10, 12, 34, 56, tzinfo=datetime.timezone.utc
    )
    assert parse_icon_datetime("2026-01-01T00:00:00") == datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


def _domain_cells(nproma, nblks, ncells, owned_rows):
    """ComIn's ``domain.cells``: ``ncells`` rows of (nproma, nblks) blocks, then padding that
    would look owned; global id of row c is 100 + c."""
    decomp = np.zeros(nproma * nblks, dtype=np.int32)
    decomp[:ncells] = 1
    decomp[owned_rows] = 0
    glb_index = np.zeros(nproma * nblks, dtype=np.int32)
    glb_index[:ncells] = 101 + np.arange(ncells)  # 1-based
    return types.SimpleNamespace(ncells=ncells, decomp_domain=decomp.reshape(nproma, nblks, order="F"), glb_index=glb_index)


NPROMA, NBLKS, NCELLS = 4, 3, 10
OWNED_ROWS = np.array([0, 2, 5, 6, 9])  # the others are halo (or padding beyond NCELLS)


def test_owned_cells_are_the_rows_without_halo_and_their_global_ids():
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    assert np.array_equal(cells.blk * NPROMA + cells.idx, OWNED_ROWS)
    assert np.array_equal(cells.ids, 100 + OWNED_ROWS)


class _ComInVariable(np.ndarray):
    """A ComIn 1.0 variable: its axes named by ``dim_semantics`` (2 nproma, 3 block, 5 level, 8 unused)."""


def _comin_variable(nlev, seed=0):
    """A 2D field is (nproma, nblks, 1, 1, 1), a 3D one (nproma, nlev, nblks, 1, 1) (job 29389282)."""
    values = np.asfortranarray(np.random.default_rng(seed).standard_normal((NPROMA, nlev, NBLKS)))
    if nlev == 1:
        variable = np.asfortranarray(values[:, 0, :])[:, :, None, None, None].view(_ComInVariable)
        variable.dim_semantics = (2, 3, 8, 8, 8)
    else:
        variable = values[..., None, None].view(_ComInVariable)
        variable.dim_semantics = (2, 5, 3, 8, 8)
    return variable, values


@pytest.mark.parametrize("nlev", [1, 3])
def test_read_and_write_follow_the_variables_dim_semantics(nlev):
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    variable, values = _comin_variable(nlev)
    expected = torch.tensor(np.array([values[c % NPROMA, :, c // NPROMA] for c in OWNED_ROWS])).float()
    torch.testing.assert_close(cells.read(variable), expected)
    cells.write(variable, expected + 1)
    torch.testing.assert_close(cells.read(variable), expected + 1)
    if nlev == 1:  # halo cells keep their values
        halo = np.setdiff1d(np.arange(NPROMA * NBLKS), OWNED_ROWS)
        assert np.array_equal(np.asarray(variable)[:, :, 0, 0, 0].ravel(order="F")[halo], values[:, 0, :].ravel(order="F")[halo])


def test_read_puts_variables_side_by_side():
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    (a, a_values), (b, b_values) = _comin_variable(2, seed=1), _comin_variable(1, seed=2)
    both = cells.read(a, b)
    assert both.shape == (len(OWNED_ROWS), 3)
    torch.testing.assert_close(both, torch.cat([cells.rows(a_values), cells.rows(b_values)], dim=1))
    assert cells.read().shape == (len(OWNED_ROWS), 0)


def test_rows_reads_plain_arrays_such_as_hhl():
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    hhl = np.asfortranarray(np.random.default_rng(3).standard_normal((NPROMA, 5, NBLKS)))
    expected = torch.tensor(np.array([hhl[c % NPROMA, -1, c // NPROMA] for c in OWNED_ROWS])).float()[:, None]
    torch.testing.assert_close(cells.rows(hhl[:, -1:]), expected)


def test_sample_interval_converts_seconds_to_whole_steps():
    assert sample_interval(600, 60) == (10, 600)
    assert sample_interval(600, 10) == (60, 600)
    assert sample_interval(600, 450) == (1, 450)
    assert sample_interval(1800, 450) == (4, 1800)
    assert sample_interval(600, 45) == (13, 585)  # the realizable interval nearest to the wanted one
    assert sample_interval(5, 60) == (1, 60)  # at least one step
    with pytest.raises(ValueError):
        sample_interval(600, 0)
