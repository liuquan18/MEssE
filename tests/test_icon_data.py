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


def _comin_array(nlev, seed=0):
    """A (nproma, nlev, nblks, 1, 1) Fortran-ordered array, as ComIn hands it out."""
    values = np.random.default_rng(seed).standard_normal((NPROMA, nlev, NBLKS))
    return np.asfortranarray(values)[..., None, None]


def test_owned_cells_are_the_rows_without_halo_and_their_global_ids():
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    assert np.array_equal(cells.blk * NPROMA + cells.idx, OWNED_ROWS)
    assert np.array_equal(cells.ids, 100 + OWNED_ROWS)


@pytest.mark.parametrize("nlev", [1, 3])
def test_read_gives_the_owned_rows_in_fortran_order(nlev):
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    array = _comin_array(nlev)
    values = cells.read(array)
    assert values.dtype == torch.float32 and values.shape == (len(OWNED_ROWS), nlev)
    expected = [array[c % NPROMA, :, c // NPROMA, 0, 0] for c in OWNED_ROWS]
    torch.testing.assert_close(values, torch.tensor(np.array(expected)).float())


def test_read_puts_arrays_side_by_side_and_reads_2d_arrays():
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    a, b = _comin_array(2, seed=1), _comin_array(1, seed=2)[:, 0, :, 0, 0]  # b: (nproma, nblks), e.g. hhl[:, -1]
    both = cells.read(a, b)
    assert both.shape == (len(OWNED_ROWS), 3)
    torch.testing.assert_close(both[:, 2], torch.tensor(b.ravel(order="F")[OWNED_ROWS]).float())
    assert cells.read().shape == (len(OWNED_ROWS), 0)


def test_write_fills_the_owned_rows_in_place_and_leaves_the_halo():
    cells = OwnedCells.of_domain(_domain_cells(NPROMA, NBLKS, NCELLS, OWNED_ROWS), CPU)
    variable = np.zeros((NPROMA, 2, NBLKS, 1, 1), order="F")
    values = torch.arange(len(OWNED_ROWS) * 2, dtype=torch.float32).view(-1, 2) + 1
    cells.write(variable, values)
    flat = variable[..., 0, 0].transpose(0, 2, 1).reshape(-1, 2, order="F")  # row c = (blk, idx) in Fortran order
    assert np.array_equal(flat[OWNED_ROWS], values.numpy())
    assert not np.delete(flat, OWNED_ROWS, axis=0).any()
    torch.testing.assert_close(cells.read(variable), values)


def test_sample_interval_converts_seconds_to_whole_steps():
    assert sample_interval(600, 60) == (10, 600)
    assert sample_interval(600, 10) == (60, 600)
    assert sample_interval(600, 450) == (1, 450)
    assert sample_interval(1800, 450) == (4, 1800)
    assert sample_interval(600, 45) == (13, 585)  # the realizable interval nearest to the wanted one
    assert sample_interval(5, 60) == (1, 60)  # at least one step
    with pytest.raises(ValueError):
        sample_interval(600, 0)
