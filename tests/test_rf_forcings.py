"""Tests for messe.reconstructor_forecaster.forcings: TOA insolation, cell position, and the
static forcings of a patch."""

import datetime

import numpy as np
import torch

from messe.reconstructor_forecaster.config import STATIC_COLUMNS
from messe.common_utils.icon_data import OwnedCells
from messe.reconstructor_forecaster.forcings import cell_position, static_forcings, toa_insolation
from messe.reconstructor_forecaster.icon_tokenizer import IconTokenizer
from icosahedron import icosahedral_mgrid
from test_icon_tokenizer import _comin_cells, comin_array
from thread_comm import run_ranks


# ----------------------------------------------------------------------------
# toa_insolation
# ----------------------------------------------------------------------------


def test_toa_insolation_geometry():
    def at(when, lon_deg, lat_deg):
        seconds = datetime.datetime(*when, tzinfo=datetime.timezone.utc).timestamp()
        return float(toa_insolation(seconds, torch.tensor([np.deg2rad(lon_deg)]), torch.tensor([np.deg2rad(lat_deg)]))[0])

    noon_equinox = (2020, 3, 20, 12, 0)
    assert 1330 < at(noon_equinox, 0, 0) < 1375  # sun near the zenith at 0E, 0N
    assert at(noon_equinox, 180, 0) == 0  # night side
    january = (2020, 1, 3, 6, 0)
    assert at(january, 30, 89.9) == 0  # polar night
    assert 500 < at(january, 30, -89.9) < 560  # polar day: tsi * sin(22.8 deg) * (r0/r)^2


def test_toa_insolation_global_mean_is_a_quarter_of_the_incoming_flux():
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 721)[:-1], np.linspace(-np.pi / 2, np.pi / 2, 361))
    weights = np.cos(lat)
    for when, distance_factor in [((2020, 1, 3, 17, 0), 1.0342), ((2020, 7, 4, 3, 0), 0.9670)]:
        seconds = datetime.datetime(*when, tzinfo=datetime.timezone.utc).timestamp()
        flux = toa_insolation(seconds, torch.from_numpy(lon), torch.from_numpy(lat)).numpy()
        mean = (flux * weights).sum() / weights.sum()
        assert abs(mean - 1361 * distance_factor / 4) < 2, (when, mean)


# ----------------------------------------------------------------------------
# cell_position
# ----------------------------------------------------------------------------


def test_cell_position_is_a_unit_vector_without_a_dateline_or_pole_jump():
    def at(lon_deg, lat_deg):
        lon, lat = torch.tensor([np.deg2rad(lon_deg)]).float(), torch.tensor([np.deg2rad(lat_deg)]).float()
        return cell_position(lon, lat)[0]

    torch.testing.assert_close(at(0, 0), torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(at(90, 0), torch.tensor([0.0, 1.0, 0.0]), atol=1e-7, rtol=0)
    torch.testing.assert_close(at(0, 90), torch.tensor([0.0, 0.0, 1.0]), atol=1e-7, rtol=0)
    torch.testing.assert_close(at(180, 30), at(-180, 30))  # dateline
    torch.testing.assert_close(at(10, 90), at(-120, 90), atol=1e-7, rtol=0)  # every longitude at the pole

    lon, lat = torch.rand(1000) * 2 * np.pi - np.pi, torch.rand(1000) * np.pi - np.pi / 2
    torch.testing.assert_close(cell_position(lon, lat).norm(dim=1), torch.ones(1000))


def test_cell_position_global_mean_is_zero_and_std_one_over_sqrt3():
    # what the plugin's global normalization of the position columns sees
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 721)[:-1], np.linspace(-np.pi / 2, np.pi / 2, 361))
    weights = np.cos(lat).ravel()[:, None]
    position = cell_position(torch.from_numpy(lon.ravel()), torch.from_numpy(lat.ravel())).numpy()
    mean = (position * weights).sum(axis=0) / weights.sum()
    std = np.sqrt((position**2 * weights).sum(axis=0) / weights.sum() - mean**2)
    np.testing.assert_allclose(mean, 0, atol=1e-3)
    np.testing.assert_allclose(std, 1 / np.sqrt(3), atol=2e-3)


# ----------------------------------------------------------------------------
# static_forcings
# ----------------------------------------------------------------------------


def test_static_forcings_are_the_columns_of_each_static_on_the_patch():
    size, nproma = 3, 100
    ml_grid = icosahedral_mgrid(n_zooms=3, n_levels=3)
    n_tokens, n_fine = len(ml_grid[0]["coords"]), len(ml_grid[-1]["coords"])
    rng = np.random.default_rng(2)
    orography = rng.uniform(0, 5000, n_fine)  # in ICON order
    rank_of_icon_cell = np.repeat(np.arange(n_tokens) * size // n_tokens, 16)
    ranks = []
    for r in range(size):
        owned = np.flatnonzero(rank_of_icon_cell == r)
        halo = rng.choice(np.flatnonzero(rank_of_icon_cell != r), 10, replace=False)
        cells, local = _comin_cells(owned, halo, n_fine, nproma, rng)
        hhl = np.asarray(comin_array(orography[local, None], nproma, cells.decomp_domain.shape[1]))[..., 0, 0]
        ranks.append((cells, hhl))  # (nproma, 1, nblks), as domain.cells.hhl[:, -1:]

    def rank_fn(comm):
        cells, hhl = ranks[comm.Get_rank()]
        icon_cells = OwnedCells.of_domain(cells, torch.device("cpu"))
        tokenizer = IconTokenizer.build(comm, icon_cells, ml_grid, [4, 5, 6], ghost_rings=True)
        surface_height = icon_cells.rows(hhl)
        every = static_forcings(list(STATIC_COLUMNS), tokenizer, surface_height)
        return tokenizer, every, static_forcings([], tokenizer, surface_height)

    for tokenizer, static, none in run_ranks(size, rank_fn):
        assert static.shape == (tokenizer.n_cells, sum(len(columns) for columns in STATIC_COLUMNS.values()))
        assert static.dtype == torch.float32
        torch.testing.assert_close(static[:, 0], torch.from_numpy(orography[tokenizer.icon_ids]).float())
        lon, lat = tokenizer.mgrids[-1]["coords"].T
        torch.testing.assert_close(static[:, 1:4], cell_position(lon, lat).float())
        torch.testing.assert_close(static[:, 4:], tokenizer.mgrids[0]["frame_direction"].repeat_interleave(16, dim=0))
        assert none.shape == (tokenizer.n_cells, 0)
