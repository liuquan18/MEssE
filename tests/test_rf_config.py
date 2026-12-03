"""Tests for reconstructor_forecaster/config.py: the file states a whole run, or it stops at startup.
The rules of the model's structure (e.g. token_len_time, the memory) are tested with the model."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from messe.reconstructor_forecaster.config import ORIENTATION_NAMES, POSITION_NAMES, load_config
from messe.reconstructor_forecaster.model import OnlineReconstructorForecaster
from messe.common_utils.nested_grid import ghost_cells, patch_mgrid
from icosahedron import icosahedral_mgrid

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config" / "fieldspace_rf_r2b8.yaml"
LON_LAT_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_lon_lat.yaml")
NEIGHBOURS_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_neighbours.yaml")
LOCAL_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_neighbours_local.yaml")
LOCAL_POS_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_neighbours_local_pos.yaml")
LOCAL_T3_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_local_t3.yaml")
MEMORY_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_kv_memory_local.yaml")
RAMP_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_kv_memory_ramp.yaml")
YEAR_CONFIG = REPO_CONFIG.with_name("fieldspace_rf_r2b8_year.yaml")


def _write(tmp_path, change):
    """The repository's config after ``change(raw)``, as a file."""
    raw = yaml.safe_load(REPO_CONFIG.read_text())
    change(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize(
    "path",
    [REPO_CONFIG, LON_LAT_CONFIG, NEIGHBOURS_CONFIG, LOCAL_CONFIG, LOCAL_POS_CONFIG, LOCAL_T3_CONFIG, MEMORY_CONFIG, RAMP_CONFIG, YEAR_CONFIG],
    ids=["default", "lon_lat", "neighbours", "local", "local_pos", "local_t3", "kv_memory_local", "kv_memory_ramp", "year"],
)
def test_repository_config_builds_the_models(path):
    config = load_config(path)
    levels = config.grid.levels
    n_zooms = levels[-1] - levels[0] + 1
    # An owned backbone cell with all 12 neighbours, and these as ghost cells.
    globe = icosahedral_mgrid(n_zooms, n_zooms)
    owned = torch.nonzero(~globe[0]["adjc_mask"].any(1))[:1, 0]
    backbone = torch.cat([owned, torch.from_numpy(ghost_cells(owned.numpy(), globe[0]["adjc"].numpy()))])
    trainer = OnlineReconstructorForecaster(
        patch_mgrid(globe, backbone), config, config.run.sample_seconds, torch.device("cpu"), n_owned=len(owned)
    )
    latent = config.grid.latent_level - levels[0]
    assert trainer.model.reconstructor.latent_features[latent] == config.reconstructor.latent_channels
    assert (trainer.model.forecaster.memory is not None) == bool(config.forecaster.memory_seconds)


def test_forcing_names_become_columns(tmp_path):
    def change(raw):
        raw["forcings"].update(icon_fields=["a", "b"], insolation=True, statics=["orography"], reconstructor=["a", "orography"])

    forcings = load_config(_write(tmp_path, change)).forcings
    assert forcings.names == ["a", "b", "insolation", "orography"] and forcings.reconstructor_columns == [0, 3]


def test_position_adds_three_columns_in_the_order_of_the_statics(tmp_path):
    def change(raw):
        raw["forcings"].update(
            icon_fields=["a"], insolation=True, statics=["orography", "position"], reconstructor=["a", "orography", *POSITION_NAMES]
        )

    config = load_config(_write(tmp_path, change))
    assert config.forcings.names == ["a", "insolation", "orography", "cos_lat_cos_lon", "cos_lat_sin_lon", "sin_lat"]
    assert config.forcings.reconstructor_columns == [0, 2, 3, 4, 5]


def test_orientation_adds_two_columns(tmp_path):
    def change(raw):
        raw["forcings"].update(icon_fields=["a"], insolation=False, statics=["position", "orientation"], reconstructor=ORIENTATION_NAMES)

    config = load_config(_write(tmp_path, change))
    assert config.forcings.names == ["a", *POSITION_NAMES, "frame_north", "frame_east"]
    assert config.forcings.reconstructor_columns == [4, 5]


def test_neighbours_config_differs_from_the_default_only_by_the_new_switches():
    default, neighbours = load_config(REPO_CONFIG), load_config(NEIGHBOURS_CONFIG)
    assert neighbours.grid.ghost_rings == 1 and "orientation" in neighbours.forcings.statics
    assert neighbours.reconstructor.token_overlap_space and neighbours.forecaster.token_overlap_space
    assert neighbours.forcings.reconstructor == default.forcings.reconstructor + ORIENTATION_NAMES
    same = replace(
        neighbours,
        grid=default.grid,
        forcings=default.forcings,
        reconstructor=replace(neighbours.reconstructor, token_overlap_space=False),
        forecaster=replace(neighbours.forecaster, token_overlap_space=False),
    )
    assert same == default
    assert not default.reconstructor.token_overlap_space and not default.forecaster.token_overlap_space


def test_local_configs_differ_from_neighbours_by_the_attention_and_the_position():
    neighbours, local, local_pos = load_config(NEIGHBOURS_CONFIG), load_config(LOCAL_CONFIG), load_config(LOCAL_POS_CONFIG)
    assert local.reconstructor.attention == local_pos.reconstructor.attention == "local"
    assert neighbours.reconstructor.attention == "global"
    assert replace(local, reconstructor=neighbours.reconstructor) == neighbours
    # The position run: the lon_lat branch's three columns, in both models.
    assert "position" in local_pos.forcings.statics and "position" not in local.forcings.statics
    assert local_pos.forcings.names == local.forcings.names[:4] + POSITION_NAMES + ORIENTATION_NAMES
    assert local_pos.forcings.reconstructor == ["ts_wtr", "sic", "orography", *POSITION_NAMES, *ORIENTATION_NAMES]
    assert replace(local_pos, forcings=local.forcings) == local
    assert all(load_config(p).reconstructor.attention == "global" for p in (REPO_CONFIG, LON_LAT_CONFIG))


def test_local_t3_config_differs_from_local_pos_only_by_the_forecasters_time_tokens_and_scope():
    local_pos, local_t3 = load_config(LOCAL_POS_CONFIG), load_config(LOCAL_T3_CONFIG)
    assert (local_t3.forecaster.n_context, local_t3.forecaster.token_len_time, local_t3.forecaster.attention) == (11, 3, "local")
    assert replace(local_t3, forecaster=local_pos.forecaster) == local_pos
    # Every other config packs all slots into one token and attends globally, as before the key existed.
    for path in (REPO_CONFIG, LON_LAT_CONFIG, NEIGHBOURS_CONFIG, LOCAL_CONFIG, LOCAL_POS_CONFIG):
        forecaster = load_config(path).forecaster
        assert forecaster.token_len_time == forecaster.n_context + 1 and forecaster.attention == "global"


def test_memory_config_differs_from_local_t3_by_the_context_and_the_memory():
    local_t3, memory = load_config(LOCAL_T3_CONFIG), load_config(MEMORY_CONFIG)
    f = memory.forecaster
    assert (f.n_context, f.token_len_time, f.attention) == (2, 3, "local")
    assert (f.memory_seconds, f.memory_skip_seconds, f.memory_topk, f.memory_gate_lr) == (86400, 172800, 32, 1e-2)
    assert (f.lr_warmup_seconds, f.memory_gate_lr_warmup_seconds) == (180000, 86400)
    assert (f.memory_initial_seconds, f.memory_span_warmup_seconds) == (86400, 0)  # no span ramp
    off = replace(
        f, n_context=11, lr_warmup_seconds=0, memory_seconds=0, memory_skip_seconds=0, memory_gate_lr_warmup_seconds=0,
        memory_initial_seconds=0,
    )
    assert replace(memory, forecaster=off) == local_t3
    # The other configs run as before the forecaster's and the gates' warm-ups existed.
    for path in (REPO_CONFIG, LON_LAT_CONFIG, NEIGHBOURS_CONFIG, LOCAL_CONFIG, LOCAL_POS_CONFIG, LOCAL_T3_CONFIG):
        other = load_config(path).forecaster
        assert (other.memory_seconds, other.lr_warmup_seconds, other.memory_gate_lr_warmup_seconds) == (0, 0, 0)
        assert (other.memory_initial_seconds, other.memory_span_warmup_seconds) == (0, 0)


def test_ramp_config_differs_from_the_memory_config_by_the_span_only():
    memory, ramp = load_config(MEMORY_CONFIG), load_config(RAMP_CONFIG)
    f = ramp.forecaster
    assert (f.memory_initial_seconds, f.memory_seconds, f.memory_span_warmup_seconds) == (86400, 864000, 2592000)
    unramped = replace(f, memory_seconds=86400, memory_span_warmup_seconds=0)
    assert replace(ramp, forecaster=unramped) == memory


def test_only_the_year_config_spreads_the_replay_over_a_growing_span():
    f = load_config(YEAR_CONFIG).forecaster
    assert (f.replay_seconds, f.replay_span_seconds, f.replay_span_start_seconds, f.replay_span_warmup_seconds) == (
        864000, 2592000, 2592000, 2592000
    )
    for path in (REPO_CONFIG, LON_LAT_CONFIG, NEIGHBOURS_CONFIG, LOCAL_CONFIG, LOCAL_POS_CONFIG, LOCAL_T3_CONFIG, MEMORY_CONFIG, RAMP_CONFIG):
        other = load_config(path).forecaster
        assert (other.replay_span_seconds, other.replay_span_start_seconds, other.replay_span_warmup_seconds) == (
            other.replay_seconds, 0, 0
        )


def test_lon_lat_config_differs_from_the_default_only_by_the_position():
    default, lon_lat = load_config(REPO_CONFIG), load_config(LON_LAT_CONFIG)
    assert lon_lat.forcings.statics == ["orography", "position"] and default.forcings.statics == ["orography"]
    assert lon_lat.forcings.reconstructor == default.forcings.reconstructor + POSITION_NAMES
    assert replace(lon_lat, forcings=default.forcings) == default


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda raw: raw["reconstructor"].update(lr_recon=1e-3), "unknown keys \\['lr_recon'\\]"),
        (lambda raw: raw["forecaster"].pop("n_context"), "missing keys \\['n_context'\\]"),
        (lambda raw: raw["forcings"].update(statics=["oromea"]), "forcings.statics: not among"),
        (lambda raw: raw["forcings"].update(position=True), "unknown keys \\['position'\\]"),
        (lambda raw: raw["forcings"].update(reconstructor=["sin_lat"]), "forcings.reconstructor"),  # no position
        (lambda raw: raw.update(extra={}), "unknown sections \\['extra'\\]"),
        (lambda raw: raw.pop("blocks"), "missing sections \\['blocks'\\]"),
        (lambda raw: raw["forcings"].update(reconstructor=["sst"]), "forcings.reconstructor"),
        (lambda raw: raw["grid"].update(ghost_rings=2), "grid.ghost_rings must be 0 or 1"),
        (lambda raw: raw["grid"].update(canonical_order=True), "unknown keys \\['canonical_order'\\]"),
        (lambda raw: raw["reconstructor"].update(attention="regional"), "reconstructor.attention must be one of"),
        (lambda raw: raw["reconstructor"].pop("attention"), "missing keys \\['attention'\\]"),
        (lambda raw: raw["forecaster"].pop("attention"), "missing keys \\['attention'\\]"),
        (lambda raw: raw["forecaster"].pop("token_len_time"), "missing keys \\['token_len_time'\\]"),
        (lambda raw: raw["forecaster"].pop("memory_topk"), "missing keys \\['memory_topk'\\]"),
        (lambda raw: raw["forecaster"].update(attention="regional"), "forecaster.attention must be one of"),
        (lambda raw: raw["forecaster"].pop("memory_initial_seconds"), "missing keys \\['memory_initial_seconds'\\]"),
        (lambda raw: raw["forecaster"].pop("replay_span_seconds"), "missing keys \\['replay_span_seconds'\\]"),
        (lambda raw: raw["forecaster"].update(replay_span_seconds=3600), "forecaster.replay_span_seconds must be >= replay_seconds"),
        (lambda raw: raw["forecaster"].update(memory_initial_seconds=600), "forecaster.memory_initial_seconds must be in"),
        (
            lambda raw: raw["forecaster"].update(memory_seconds=3600, memory_initial_seconds=0),
            "forecaster.memory_initial_seconds must be in",
        ),
        (
            lambda raw: raw["forecaster"].update(memory_seconds=3600, memory_initial_seconds=600),
            "forecaster.memory_span_warmup_seconds must be > 0",
        ),
    ],
)
def test_wrong_files_stop_at_startup(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_config(_write(tmp_path, change))


def test_exponents_without_a_dot_are_numbers(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(REPO_CONFIG.read_text().replace("lr: 1.0e-3", "lr: 1e-3"))
    assert load_config(path).reconstructor.lr == 1e-3
