"""Tests for messe.reconstructor_forecaster.forcings: TOA insolation, cell position, and the forcing columns of a
patch with their normalization over the globe."""

import datetime

import numpy as np
import pytest
import torch
from icosahedron import icosahedral_mgrid
from test_icon_tokenizer import _comin_cells, comin_array
from thread_comm import run_ranks

from messe.common_utils.icon_data import OwnedCells
from messe.reconstructor_forecaster.config import STATIC_FORCINGS, ForcingsConfig
from messe.reconstructor_forecaster.forcings import Forcings, cell_position, toa_insolation
from messe.reconstructor_forecaster.icon_tokenizer import IconTokenizer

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
    # what the global normalization of the position columns sees
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, 721)[:-1], np.linspace(-np.pi / 2, np.pi / 2, 361))
    weights = np.cos(lat).ravel()[:, None]
    position = cell_position(torch.from_numpy(lon.ravel()), torch.from_numpy(lat.ravel())).numpy()
    mean = (position * weights).sum(axis=0) / weights.sum()
    std = np.sqrt((position**2 * weights).sum(axis=0) / weights.sum() - mean**2)
    np.testing.assert_allclose(mean, 0, atol=1e-3)
    np.testing.assert_allclose(std, 1 / np.sqrt(3), atol=2e-3)


# ----------------------------------------------------------------------------
# Forcings
# ----------------------------------------------------------------------------

SIZE, NPROMA = 3, 100
SECONDS = datetime.datetime(2020, 1, 3, 6, 0, tzinfo=datetime.timezone.utc).timestamp()
ML_GRID = icosahedral_mgrid(n_zooms=3, n_levels=3)
N_FINE = len(ML_GRID[-1]["coords"])
RNG = np.random.default_rng(2)
OROGRAPHY = RNG.uniform(0, 5000, N_FINE)  # in ICON order
SST = RNG.uniform(270, 300, N_FINE)


def _ranks():
    """ComIn's cells and the surface height (as ``domain.cells.hhl[:, -1:]``) of each rank."""
    n_tokens = len(ML_GRID[0]["coords"])
    rank_of_icon_cell = np.repeat(np.arange(n_tokens) * SIZE // n_tokens, 16)
    ranks = []
    for r in range(SIZE):
        owned = np.flatnonzero(rank_of_icon_cell == r)
        halo = RNG.choice(np.flatnonzero(rank_of_icon_cell != r), 10, replace=False)
        cells, local = _comin_cells(owned, halo, N_FINE, NPROMA, RNG)
        hhl = np.asarray(comin_array(OROGRAPHY[local, None], NPROMA, cells.decomp_domain.shape[1]))[..., 0, 0]
        ranks.append((cells, hhl))  # (nproma, 1, nblks)
    return ranks


RANKS = _ranks()


def _on_ranks(fn):
    """``fn(forcings, tokenizer, sst)`` on every rank, with the patch's Forcings of one ICON field, the SST."""

    def rank_fn(comm):
        cells, hhl = RANKS[comm.Get_rank()]
        icon_cells = OwnedCells.of_domain(cells, torch.device("cpu"))
        tokenizer = IconTokenizer.build(comm, icon_cells, ML_GRID, [4, 5, 6])
        forcings = Forcings(ForcingsConfig(icon_fields=["sst"]), comm, tokenizer, icon_cells.rows(hhl))
        sst = torch.from_numpy(SST[tokenizer.icon_ids, None]).float()
        return fn(forcings, tokenizer, sst)

    return run_ranks(SIZE, rank_fn)


def test_columns_are_icon_fields_insolation_and_the_statics_of_the_patch():
    def fn(forcings, tokenizer, sst):
        return forcings.columns(SECONDS, sst), tokenizer

    for columns, tokenizer in _on_ranks(fn):
        assert columns.shape == (tokenizer.n_cells, 2 + len(STATIC_FORCINGS)) and columns.dtype == torch.float32
        lon, lat = tokenizer.mgrids[-1]["coords"].T
        torch.testing.assert_close(columns[:, 0], torch.from_numpy(SST[tokenizer.icon_ids]).float())
        torch.testing.assert_close(columns[:, 1], toa_insolation(SECONDS, lon, lat).float())
        torch.testing.assert_close(columns[:, 2], torch.from_numpy(OROGRAPHY[tokenizer.icon_ids]).float())
        torch.testing.assert_close(columns[:, 3:6], cell_position(lon, lat).float())
        torch.testing.assert_close(columns[:, 6:], tokenizer.mgrids[0]["frame_direction"].repeat_interleave(16, dim=0))


def test_fit_normalizes_each_column_over_the_globe_and_levels_are_its_zoom_means():
    """Every ICON cell is in exactly one patch's own tokens, so the mean/std are those of the globe."""

    def fn(forcings, tokenizer, sst):
        assert not forcings.fitted
        forcings.fit(forcings.columns(SECONDS, sst))
        levels = forcings.levels(SECONDS, sst)
        normalized = (forcings.columns(SECONDS, sst) - forcings.mean) / forcings.std
        return forcings, levels, tokenizer.means(normalized)

    lon, lat = ML_GRID[-1]["coords"].T
    globe_columns = torch.cat(
        [torch.from_numpy(SST[:, None]), toa_insolation(SECONDS, lon, lat)[:, None].double(), torch.from_numpy(OROGRAPHY[:, None])],
        dim=1,
    )
    for forcings, levels, expected in _on_ranks(fn):
        assert forcings.fitted and forcings.names == ["sst", "insolation", *STATIC_FORCINGS]
        torch.testing.assert_close(forcings.mean[:3], globe_columns.mean(dim=0).float(), rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(forcings.std[:3], globe_columns.std(dim=0, unbiased=False).float(), rtol=1e-5, atol=1e-3)
        assert sorted(levels) == [0, 1, 2]
        assert all(torch.allclose(levels[z], expected[z], atol=1e-6) for z in levels)


def test_a_column_without_spread_stops_training():
    def fn(forcings, tokenizer, sst):
        forcings.fit(forcings.columns(SECONDS, torch.zeros_like(sst)))

    with pytest.raises(RuntimeError, match=r"read wrongly\? \['sst'\]"):
        _on_ranks(fn)


def test_state_round_trip_before_and_after_the_fit():
    def fn(forcings, tokenizer, sst):
        unfitted = forcings.state_dict()
        forcings.fit(forcings.columns(SECONDS, sst))
        fitted = forcings.state_dict()
        forcings.load_state_dict(unfitted)
        was_unfitted = not forcings.fitted
        forcings.load_state_dict(fitted)
        return was_unfitted, forcings, fitted

    for was_unfitted, forcings, fitted in _on_ranks(fn):
        assert was_unfitted and forcings.fitted and fitted["forcings"] == forcings.names
        assert torch.equal(forcings.mean, fitted["forcing_mean"]) and torch.equal(forcings.std, fitted["forcing_std"])
        with pytest.raises(RuntimeError, match="the state has the forcings"):
            forcings.load_state_dict({**fitted, "forcings": ["sic", *forcings.names[1:]]})
