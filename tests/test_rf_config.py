"""Tests for reconstructor_forecaster/config.py: the file states a whole run, or it stops at startup."""

from dataclasses import fields
from pathlib import Path

import pytest
import torch
import yaml
from icosahedron import icosahedral_mgrid

from messe.common_utils.nested_grid import ghost_cells, patch_mgrid
from messe.reconstructor_forecaster.config import STATIC_FORCINGS, ForcingsConfig, load_config, sample_steps
from messe.reconstructor_forecaster.trainer import OnlineReconstructorForecaster

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
YEAR_CONFIG = CONFIG_DIR / "fieldspace_rf_r2b8_year.yaml"
RESTART_TEST_CONFIG = CONFIG_DIR / "fieldspace_rf_r2b8_restart_test.yaml"


def _write(tmp_path, change):
    """The year config after ``change(raw)``, as a file."""
    raw = yaml.safe_load(YEAR_CONFIG.read_text())
    change(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("path", [YEAR_CONFIG, RESTART_TEST_CONFIG], ids=["year", "restart_test"])
def test_repository_config_builds_the_models(path):
    config = load_config(path)
    levels = config.grid.levels
    n_zooms = levels[-1] - levels[0] + 1
    # An owned backbone cell with all 12 neighbours, and these as ghost cells.
    globe = icosahedral_mgrid(n_zooms, n_zooms)
    owned = torch.nonzero(~globe[0]["adjc_mask"].any(1))[:1, 0]
    backbone = torch.cat([owned, torch.from_numpy(ghost_cells(owned.numpy(), globe[0]["adjc"].numpy()))])
    sample_seconds = config.run.sample_seconds
    trainer = OnlineReconstructorForecaster(patch_mgrid(globe, backbone), config, sample_seconds, torch.device("cpu"), len(owned))
    latent = config.grid.latent_level - levels[0]
    assert trainer.model.reconstructor.latent_features[latent] == config.reconstructor.latent_channels
    memory = trainer.model.forecaster.memory
    assert len(memory.seconds) == config.forecaster.n_context + sample_steps(config.memory.seconds, sample_seconds)
    assert trainer.replay_buffer.size == sample_steps(config.replay.seconds, sample_seconds)


def test_the_restart_test_is_the_year_run_with_shorter_model_times():
    year, test = load_config(YEAR_CONFIG), load_config(RESTART_TEST_CONFIG)
    for section in fields(year):
        a, b = getattr(year, section.name), getattr(test, section.name)
        same = [f.name for f in fields(a) if not f.name.endswith("seconds")]
        assert [getattr(a, name) for name in same] == [getattr(b, name) for name in same], section.name


def test_forcing_columns_are_the_icon_fields_the_insolation_and_the_statics():
    forcings = ForcingsConfig(icon_fields=["ts_wtr", "sic"])
    assert forcings.names == ["ts_wtr", "sic", "insolation", *STATIC_FORCINGS]
    assert forcings.reconstructor_columns == [0, 1, *range(3, 3 + len(STATIC_FORCINGS))]  # all but the insolation


def test_model_times_become_whole_sample_steps():
    assert [sample_steps(seconds, 600) for seconds in (0, 599, 600, 1199, 864000)] == [0, 0, 1, 1, 1440]


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda raw: raw["reconstructor"].update(lr_recon=1e-3), "unknown keys \\['lr_recon'\\]"),
        (lambda raw: raw["forecaster"].pop("n_context"), "missing keys \\['n_context'\\]"),
        (lambda raw: raw.update(extra={}), "unknown sections \\['extra'\\]"),
        (lambda raw: raw.pop("memory"), "missing sections \\['memory'\\]"),
        (lambda raw: raw["grid"].update(ghost_rings=1), "unknown keys \\['ghost_rings'\\]"),  # always on
        (lambda raw: raw["forcings"].update(insolation=True), "unknown keys \\['insolation'\\]"),  # always on
        (lambda raw: raw["forecaster"].update(memory_seconds=0), "unknown keys \\['memory_seconds'\\]"),  # in `memory`
        (lambda raw: raw["replay"].update(span_seconds=3600), "replay.span_seconds must be >= seconds"),
        (lambda raw: raw["memory"].update(initial_seconds=0), "memory.initial_seconds must be in"),
        (lambda raw: raw["memory"].update(initial_seconds=1e7), "memory.initial_seconds must be in"),
    ],
)
def test_wrong_files_stop_at_startup(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_config(_write(tmp_path, change))


def test_exponents_without_a_dot_are_numbers(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(YEAR_CONFIG.read_text().replace("  lr: 1.0e-3", "  lr: 1e-3"))
    assert load_config(path).reconstructor.lr == 1e-3
