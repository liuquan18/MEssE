"""Tests for reconstructor_forecaster/model.py on a small synthetic nested patch.

Levels 0, 2, 3, 4 (backbone 0, level 1 has a grid layer but no data), latent
level 2: two compression stages. Two forcings unless a test says otherwise:
column 0 conditions both models, column 1 (like the insolation) only the
forecaster. CPU only, no comin, no MPI.
"""

import functools
from dataclasses import replace

import numpy as np
import pytest
import torch
from icosahedron import icosahedral_mgrid

from messe.common_utils.nested_grid import ghost_cells, patch_mgrid
from messe.reconstructor_forecaster.config import (
    BlocksConfig,
    Config,
    ForcingsConfig,
    ForecasterConfig,
    GridConfig,
    ReconstructorConfig,
    RunConfig,
    TrainingConfig,
)
from messe.reconstructor_forecaster.icon_tokenizer import (
    join_levels,
    level_means,
    split_levels,
)
from messe.reconstructor_forecaster.model import (
    BlockConfigs,
    OnlineReconstructorForecaster,
    autoencoder_configs,
)
from messe.reconstructor_forecaster.latent_replay import Window, append_slot, stack_windows

LEVELS, LATENT_LEVEL, N_CONTEXT, NLEV = [0, 2, 3, 4], 2, 3, 1
N_FORCINGS = 2
T0, DT = 1.78e9, 600.0
N_BACKBONE = 10
N_FINE = N_BACKBONE * 4**4
ZOOMS = [level - LEVELS[0] for level in LEVELS]
CPU = torch.device("cpu")

SMALL = Config(
    run=RunConfig(icon_var="uas", sample_seconds=DT, dry_run_seconds=0.0, save_interval_seconds=DT, log_seconds=DT),
    grid=GridConfig(dir="", levels=LEVELS, latent_level=LATENT_LEVEL, ghost_rings=0),
    forcings=ForcingsConfig(icon_fields=["a", "b"], insolation=False, statics=[], reconstructor=["a"]),
    blocks=BlocksConfig(att_dim=16, n_head_channels=4, hidden_dim=16, embed_dim=8),
    training=TrainingConfig(grad_clip=1.0),
    reconstructor=ReconstructorConfig(
        n_blocks=1, latent_channels=4, inner_channels=None, time_input=True, token_overlap_space=False,
        attention="global", ema_decay=0.99, lr=2e-4, lr_warmup_seconds=0.0,
    ),
    forecaster=ForecasterConfig(
        n_blocks=1, n_context=N_CONTEXT, token_len_time=N_CONTEXT + 1, token_overlap_space=False, attention="global",
        lr=2e-4, lr_warmup_seconds=0.0, replay_seconds=0.0, replay_skip_seconds=0.0, replay_batch=10,
        replay_span_seconds=0.0, replay_span_start_seconds=0.0, replay_span_warmup_seconds=0.0,
        memory_seconds=0.0, memory_skip_seconds=0.0, memory_topk=32, memory_gate_lr=1e-2,
        memory_gate_lr_warmup_seconds=0.0, memory_initial_seconds=0.0, memory_span_warmup_seconds=0.0,
    ),
)


def small_config(n_forcings=N_FORCINGS, **sections) -> Config:
    """SMALL with its first ``n_forcings`` forcings and the keys of ``sections`` changed, e.g.
    ``forecaster={"lr": 0.0}``. A replay without a span of its own keeps its span."""
    if "replay_seconds" in sections.get("forecaster", {}):
        sections["forecaster"] = {"replay_span_seconds": sections["forecaster"]["replay_seconds"], **sections["forecaster"]}
    forcings = ForcingsConfig(icon_fields=["a", "b"][:n_forcings], insolation=False, statics=[], reconstructor=["a"][:n_forcings])
    changed = {name: replace(getattr(SMALL, name), **keys) for name, keys in sections.items()}
    return replace(SMALL, forcings=forcings, **changed)


def _levels(x):
    return split_levels(x, ZOOMS)


def _means(h):
    return level_means(h, ZOOMS)


def _field_of(increment):
    """The increment levels as a field, None while the context fills."""
    return None if increment is None else join_levels(increment, ZOOMS)


@functools.cache
def _globe():
    return icosahedral_mgrid(n_zooms=5, n_levels=5)


def _trainer(n_forcings=N_FORCINGS, n_owned=None, backbone=None, **sections):
    """A trainer on the ``backbone`` cells of the icosahedral test globe (default: the first 10)."""
    torch.manual_seed(0)
    backbone = torch.arange(N_BACKBONE) if backbone is None else backbone
    return OnlineReconstructorForecaster(patch_mgrid(_globe(), backbone), small_config(n_forcings, **sections), DT, CPU, n_owned)


def _field(k):
    torch.manual_seed(100 + k)
    return torch.randn(N_FINE, NLEV)


def _forcings(k, n_forcings=N_FORCINGS):
    torch.manual_seed(200 + k)
    return torch.randn(N_FINE, n_forcings)


def _train(trainer, n_steps, n_forcings=N_FORCINGS):
    """``n_steps`` sample steps; returns the stats of the last one."""
    for k in range(n_steps):
        stats = trainer.train_step(_levels(_field(k)), _means(_forcings(k, n_forcings)), T0 + k * DT)
    return stats


def _predict(trainer, k, n_forcings=N_FORCINGS):
    """The increment to sample step k, with the forcings of step k."""
    return _field_of(trainer.predict_increment(T0 + k * DT, _means(_forcings(k, n_forcings))))


@pytest.mark.parametrize("latent_zoom, latent", [(2, {0: 1, 2: 4}), (3, {0: 1, 2: 1, 3: 4})])
def test_latent_levels_and_channels(latent_zoom, latent):
    *_, latent_features = autoencoder_configs([0, 2, 3, 4], latent_zoom, 4, 1, BlockConfigs(16, 4, 16, 8, 0))
    assert latent_features == latent


def test_context_fills_before_training_and_forecasting():
    trainer = _trainer()
    for k in range(N_CONTEXT):
        assert trainer.train_step(_levels(_field(k)), _means(_forcings(k)), T0 + k * DT) == {}
    assert _predict(trainer, N_CONTEXT) is not None
    stats = trainer.train_step(_levels(_field(N_CONTEXT)), _means(_forcings(N_CONTEXT)), T0 + N_CONTEXT * DT)
    assert set(stats) == {"recon", "state_ms", "latent_mse", "latent_persist"}
    assert sorted(stats["recon"]) == sorted(stats["state_ms"]) == [0, 2, 3, 4]
    assert sorted(stats["latent_mse"]) == sorted(stats["latent_persist"]) == [0, 2]  # latent levels


@pytest.mark.parametrize("n_forcings", [0, N_FORCINGS])
def test_untrained_forecast_is_persistence(n_forcings):
    trainer = _trainer(n_forcings)
    _train(trainer, N_CONTEXT, n_forcings)
    increment = _predict(trainer, N_CONTEXT, n_forcings)
    assert increment.shape == (N_FINE, NLEV)
    assert increment.abs().max() < 1e-4


@pytest.mark.parametrize("replay", [{}, {"replay_seconds": 4 * DT, "replay_batch": 2}])
def test_untrained_latent_loss_is_the_persistence_mse(replay):
    """An untrained forecaster returns the newest context latent, so its
    latent loss per level is the logged persistence reference, also over a
    replay batch."""
    stats = _train(_trainer(forecaster={"lr": 0.0, **replay}), N_CONTEXT + 3)
    for zoom, value in stats["latent_mse"].items():
        assert value == pytest.approx(stats["latent_persist"][zoom], rel=1e-3), zoom


def _forward(trainer, k=N_CONTEXT):
    """The training pass at sample step k on the live window, with the
    forcing levels made leaves that collect gradients."""
    model = trainer.model
    context, context_forcings, seconds = trainer.replay_buffer.context()
    forcings = {z: f.clone().requires_grad_() for z, f in _means(_forcings(k)).items()}
    window_forcings = {z: torch.cat([f, forcings[z].detach()], dim=1).requires_grad_()
                       for z, f in context_forcings.items()}
    window = Window(context, {}, window_forcings, [seconds + [T0 + k * DT]])  # a batch of one; no target needed
    recon, forecast = model(_levels(_field(k)), T0 + k * DT, forcings, window)
    return recon, forecast, forcings, window_forcings


def test_models_are_trained_independently():
    """The forecast loss never reaches the reconstructor, the reconstruction
    loss never reaches the forecaster, and the frozen copy gets no gradient."""
    trainer = _trainer()
    _train(trainer, N_CONTEXT)
    model = trainer.model
    recon, forecast, _, _ = _forward(trainer)
    assert all(r.shape[1] == 1 for r in recon.values()) and all(f.shape[1] == 1 for f in forecast.values())

    sum(f.square().sum() for f in forecast.values()).backward(retain_graph=True)
    assert all(p.grad is None for p in model.reconstructor.parameters())
    assert all(p.grad is None for p in model.frozen.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.forecaster.parameters())

    model.zero_grad(set_to_none=True)
    sum(r.square().sum() for r in recon.values()).backward()
    assert all(p.grad is None for p in model.forecaster.parameters())


def test_reconstructor_sees_only_its_forcings_at_every_zoom():
    """The gates start near zero, so the dependence on the forcings is tiny
    but present: on column 0 at every field zoom, never on column 1."""
    trainer = _trainer()
    _train(trainer, N_CONTEXT)
    recon, _, forcings, _ = _forward(trainer)
    sum(r.sum() for r in recon.values()).backward()
    for zoom, f in forcings.items():
        if zoom in (2, 3, 4):  # the finest zoom of some reconstructor block
            assert f.grad[..., 0].abs().sum() > 0, zoom
        assert f.grad is None or torch.equal(f.grad[..., 1], torch.zeros_like(f.grad[..., 1])), zoom


def test_forecaster_sees_every_forcing_of_every_slot_on_its_latent_zoom():
    trainer = _trainer()
    _train(trainer, N_CONTEXT)
    _, forecast, _, window_forcings = _forward(trainer)
    assert sorted(window_forcings) == [2]
    sum(f.sum() for f in forecast.values()).backward()
    grad = window_forcings[2].grad
    assert grad.shape[1] == N_CONTEXT + 1  # context steps, then the forecast slot
    assert all(grad[:, slot, :, column].abs().sum() > 0 for slot in range(N_CONTEXT + 1) for column in range(2))


@pytest.mark.parametrize("replay", [{}, {"replay_seconds": 4 * DT}])
def test_every_trainable_parameter_gets_a_gradient_in_one_pass(replay):
    """DDP (find_unused_parameters=False) needs this, with and without replay."""
    trainer = _trainer(forecaster=replay)
    _train(trainer, N_CONTEXT + 2)
    seen = {}
    for name, p in trainer.model.named_parameters():
        if p.requires_grad:
            p.register_hook(lambda g, name=name: seen.__setitem__(name, True))
    k = N_CONTEXT + 2
    trainer.train_step(_levels(_field(k)), _means(_forcings(k)), T0 + k * DT)
    trainable = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    assert any("CellForcingEmbedder" in n for n in trainable)
    assert trainable and sorted(seen) == sorted(trainable)


def test_frozen_copy_follows_the_reconstructor_slowly():
    trainer = _trainer(reconstructor={"ema_decay": 0.9})
    _train(trainer, N_CONTEXT + 3)
    live = torch.cat([p.flatten() for p in trainer.model.reconstructor.parameters()])
    frozen = torch.cat([p.flatten() for p in trainer.model.frozen.module.parameters()])
    assert int(trainer.model.frozen.n_averaged) == 3
    assert not torch.equal(live, frozen)
    assert (live - frozen).abs().max() < 0.1


def test_batched_forecast_matches_the_single_window_forecast():
    trainer = _trainer()
    _train(trainer, N_CONTEXT)
    model = trainer.model
    context, forcings, seconds = trainer.replay_buffer.context()
    forcings = {z: torch.cat([f, f[:, -1:]], dim=1) for z, f in forcings.items()}
    times = seconds + [T0 + N_CONTEXT * DT]
    single = model.forecast(context, forcings, [times])
    other = {z: torch.randn_like(c) for z, c in context.items()}
    other_forcings = {z: torch.randn_like(f) for z, f in forcings.items()}
    batch = model.forecast({z: torch.cat([context[z], other[z], other[z]]) for z in context},
                           {z: torch.cat([forcings[z], other_forcings[z], forcings[z]]) for z in forcings},
                           [times, [s + 3600 for s in times], [s + 7200 for s in times]])
    for z in single:
        assert batch[z].shape[0] == 3
        assert torch.allclose(batch[z][:1], single[z], atol=1e-5), z


def test_replay_starts_with_the_second_update():
    """The first update has an empty buffer, so it equals training without
    replay; its window is the first chunk, stored afterwards."""
    off, on = _trainer(), _trainer(forecaster={"replay_seconds": 4 * DT, "replay_batch": 2})
    for k in range(N_CONTEXT + 2):
        s_off = off.train_step(_levels(_field(k)), _means(_forcings(k)), T0 + k * DT)
        s_on = on.train_step(_levels(_field(k)), _means(_forcings(k)), T0 + k * DT)
        if k == N_CONTEXT:
            assert s_on.pop("replay")["chunks"] == 0 and s_on == s_off
    assert s_on["latent_mse"] != s_off["latent_mse"]  # the second update draws chunk 0
    assert list(on.replay_buffer.chunks) == [0] and not off.replay_buffer.chunks
    assert len(on.replay_buffer.live) == len(off.replay_buffer.live) == N_CONTEXT


def test_forecaster_batch_is_the_new_window_plus_the_drawn_ones():
    """With a draw as large as the buffer, the batch of the update whose live window is the 4th chunk is
    exactly the 4 chunks in the replay buffer afterwards, so its persistence reference is their mean."""
    length = N_CONTEXT + 1
    trainer = _trainer(forecaster={"replay_seconds": 4 * length * DT, "replay_batch": 10})
    stats = _train(trainer, 4 * length)
    windows = list(trainer.replay_buffer.chunks.values())
    assert list(trainer.replay_buffer.chunks) == [0, 1, 2, 3]
    assert stats["replay"] == {"span_d": 4 * length * DT / 86400, "chunks": 3}  # the live window joins afterwards
    for z, value in stats["latent_persist"].items():
        expected = sum(float((w.target[z] - w.context[z][:, :, -1:]).square().mean()) for w in windows) / 4
        assert value == pytest.approx(expected, rel=1e-5), z


def test_stored_window_holds_the_context_target_forcings_and_times():
    trainer = _trainer(forecaster={"replay_seconds": 4 * DT})
    _train(trainer, N_CONTEXT)
    context, _, _ = trainer.replay_buffer.context()
    trainer.train_step(_levels(_field(N_CONTEXT)), _means(_forcings(N_CONTEXT)), T0 + N_CONTEXT * DT)
    assert list(trainer.replay_buffer.chunks) == [0]
    window = trainer.replay_buffer.chunks[0]
    assert window.seconds == [T0 + k * DT for k in range(N_CONTEXT + 1)]
    assert all(torch.equal(window.context[z], context[z]) for z in context)
    _, cached, _ = trainer.replay_buffer.latest  # c̄_t, added after the update
    assert all(torch.equal(window.target[z], cached[z]) for z in cached)
    expected = [_means(_forcings(k))[2] for k in range(N_CONTEXT + 1)]
    assert torch.equal(window.forcings[2], torch.cat(expected, dim=1))  # forecaster forcings, on its latent zoom


def test_forecast_slot_and_both_decodes_use_the_given_forcings_and_the_latest_time():
    trainer = _trainer()
    _train(trainer, N_CONTEXT)
    latest_seconds, latest, _ = trainer.replay_buffer.latest
    model = trainer.model
    decoded, decode = [], model.decode_frozen
    model.decode_frozen = lambda latent, seconds, forcings: decoded.append((seconds, forcings)) or decode(latent, seconds, forcings)
    slots, forecast = [], model.forecast
    model.forecast = lambda context, forcings, times: slots.append(forcings) or forecast(context, forcings, times)
    h = _forcings(N_CONTEXT)
    increment = _field_of(trainer.predict_increment(T0 + N_CONTEXT * DT, _means(h)))
    assert increment.shape == (N_FINE, NLEV)
    (s_forecast, f_forecast), (s_last, f_last) = decoded
    assert s_forecast == s_last == latest_seconds and f_forecast is f_last
    assert all(torch.equal(f_forecast[z], f) for z, f in _means(h).items())
    assert torch.equal(slots[0][2][:, -1:], _means(h)[2])  # the forecast slot


def test_persistence_forecast_gives_exactly_zero_increment():
    """If the forecaster returns the latest latent, the two decodes see the
    same input with the same forcings at the same time, so nothing the decoder
    does with them can leak into the increment."""
    trainer = _trainer()
    _train(trainer, N_CONTEXT)
    _, latest, _ = trainer.replay_buffer.latest
    trainer.model.forecast = lambda context, forcings, times: dict(latest)
    assert torch.equal(_predict(trainer, N_CONTEXT), torch.zeros(N_FINE, NLEV))


def test_reconstructor_without_time_ignores_the_clock_but_the_forecaster_does_not():
    trainer = _trainer(reconstructor={"time_input": False})
    model = trainer.model
    levels, forcings = _levels(_field(0)), _means(_forcings(0))
    with torch.no_grad():
        noon, midnight = model.encode_frozen(levels, T0, forcings), model.encode_frozen(levels, T0 + 43200, forcings)
        assert all(torch.equal(noon[z], midnight[z]) for z in noon)
        decoded = [model.decode_frozen(noon, s, forcings) for s in (T0, T0 + 43200)]
        assert all(torch.equal(decoded[0][z], decoded[1][z]) for z in decoded[0])
    _train(trainer, N_CONTEXT)
    seen, forecaster = [], model.forecaster.forward
    model.forecaster.forward = lambda context, emb, times: seen.append(emb["TimeEmbedder"][0].clone()) or forecaster(context, emb, times)
    _predict(trainer, N_CONTEXT)
    expected = torch.tensor([[(T0 + k * DT) / 86400 for k in range(N_CONTEXT + 1)]])
    assert torch.allclose(seen[0], expected)  # context times then the forecast time, in days


def test_inner_channels_widen_the_intermediate_level_only():
    """Latent 4 channels at zoom 2, the intermediate zoom 3 with 6: the encoder
    folds r8 into 6 channels at zoom 3, then into 4 at zoom 2; the decoder
    mirrors it; the latent and a full round trip keep their shapes."""
    encoder, decoder, latent = autoencoder_configs([0, 2, 3, 4], 2, 4, 1, BlockConfigs(16, 4, 16, 8, 0), 6)
    assert latent == {0: 1, 2: 4}
    assert [encoder[k].target_features for k in ("compress_0", "compress_1")] == [6, 4]
    assert decoder["decompress_1"].target_features == {2: 1, 3: 6}
    model = _trainer(reconstructor={"inner_channels": 6}).model
    levels, forcings = _levels(_field(0)), _means(_forcings(0))
    with torch.no_grad():
        c = model.encode_frozen(levels, T0, forcings)
        out = model.decode_frozen(c, T0, forcings)
    assert {z: t.shape[-1] for z, t in c.items()} == {0: 1, 2: 4}
    assert all(out[z].shape == levels[z].shape for z in levels)


@pytest.mark.parametrize("forecaster_warmup", [0, 2])
def test_each_models_learning_rate_ramps_up_over_its_own_warmup(forecaster_warmup):
    trainer = _trainer(
        reconstructor={"lr": 1e-3, "lr_warmup_seconds": 4 * DT},
        forecaster={"lr": 5e-4, "lr_warmup_seconds": forecaster_warmup * DT},
    )
    seen = []
    trainer.optimizer.register_step_pre_hook(lambda optimizer, *_: seen.append([g["lr"] for g in optimizer.param_groups]))
    _train(trainer, N_CONTEXT + 6)
    forecaster = (0.5, 1.0, 1.0, 1.0, 1.0, 1.0) if forecaster_warmup else (1.0,) * 6
    expected = [lr for f_r, f_f in zip((0.25, 0.5, 0.75, 1.0, 1.0, 1.0), forecaster) for lr in (1e-3 * f_r, 5e-4 * f_f)]
    assert sum(seen, []) == pytest.approx(expected)


def test_reconstructor_does_not_depend_on_the_forecasters_training():
    """The split over many updates, not one backward: a forecaster that learns
    (with replay) and one that does not leave the reconstructor and its frozen
    copy the same, bit for bit."""
    learning = _trainer(forecaster={"replay_seconds": 4 * DT, "replay_batch": 2})
    static = _trainer(forecaster={"lr": 0.0})
    initial = {k: v.clone() for k, v in learning.model.forecaster.state_dict().items()}
    _train(learning, N_CONTEXT + 6)
    _train(static, N_CONTEXT + 6)
    for module in ("reconstructor", "frozen"):
        a, b = getattr(learning.model, module).state_dict(), getattr(static.model, module).state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a), module
    assert not all(torch.equal(learning.model.forecaster.state_dict()[k], v) for k, v in initial.items())
    assert all(torch.equal(static.model.forecaster.state_dict()[k], v) for k, v in initial.items())


# --- canonical grids: token overlap and ghost cells --------------------------------------------

N_OWNED = 2  # owned backbone cells of the neighbour patch; the rest of it are their ghost cells
OVERLAP = {"token_overlap_space": True}
LOCAL = {**OVERLAP, "attention": "local"}


def _neighbour_trainer(n_owned=N_OWNED, **sections):
    """Two owned backbone cells of the icosahedral test grid, then the cells that touch them.
    With ``n_owned=None`` all of them count as owned."""
    globe = _globe()
    touching = globe[0]["adjc"].numpy()
    centre = int(np.flatnonzero(~globe[0]["adjc_mask"].any(1).numpy())[0])  # a cell with all 12 neighbours
    owned = np.array([centre, touching[centre, 1]])
    backbone = torch.from_numpy(np.concatenate([owned, ghost_cells(owned, touching)]))
    return _trainer(n_owned=n_owned, backbone=backbone, **sections)


def _patch_values(trainer, k, width):
    """Random values on the trainer's patch: (n_fine, width)."""
    torch.manual_seed(300 + k)
    return torch.randn(len(trainer.model.reconstructor.ae.grid_layers["4"].adjc), width)


def _train_patch(trainer, n_steps):
    for k in range(n_steps):
        stats = trainer.train_step(_levels(_patch_values(trainer, k, NLEV)), _means(_patch_values(trainer, 50 + k, N_FORCINGS)), T0 + k * DT)
    return stats


def _n_parameters(module):
    return sum(p.numel() for p in module.parameters())


def test_token_overlap_gives_each_model_the_ring_and_trains():
    plain = _neighbour_trainer()
    overlap = _neighbour_trainer(reconstructor=OVERLAP, forecaster=OVERLAP)
    only_forecaster = _neighbour_trainer(forecaster=OVERLAP)
    assert _n_parameters(overlap.model.reconstructor) > _n_parameters(plain.model.reconstructor)
    assert _n_parameters(overlap.model.forecaster) > _n_parameters(plain.model.forecaster)
    assert _n_parameters(only_forecaster.model.reconstructor) == _n_parameters(plain.model.reconstructor)
    # Untrained, the gates are closed: the forecast is persistence, with or without the ring.
    _train_patch(overlap, N_CONTEXT)
    increment = _field_of(overlap.predict_increment(T0 + N_CONTEXT * DT, _means(_patch_values(overlap, 99, N_FORCINGS))))
    assert increment.abs().max() < 1e-6
    before = [p.detach().clone() for p in overlap.model.parameters() if p.requires_grad]
    stats = _train_patch(overlap, N_CONTEXT + 3)
    assert set(stats) == {"recon", "state_ms", "latent_mse", "latent_persist"}
    assert all(torch.isfinite(torch.tensor(list(part.values()))).all() for part in stats.values())
    after = [p for p in overlap.model.parameters() if p.requires_grad]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_local_forecaster_attention_keeps_the_parameters_and_trains():
    """The forecaster's attention scope only changes which tokens a token attends to, not the weights."""
    plain = _neighbour_trainer(forecaster=OVERLAP)
    local = _neighbour_trainer(forecaster=LOCAL)
    assert _n_parameters(local.model.forecaster) == _n_parameters(plain.model.forecaster)
    overlaps = lambda model: [m.seq_overlap_space for m in model.modules() if hasattr(m, "seq_overlap_space")]  # noqa: E731
    assert overlaps(local.model.forecaster) and all(overlaps(local.model.forecaster))
    assert not any(overlaps(plain.model.forecaster))
    stats = _train_patch(local, N_CONTEXT + 3)
    assert all(torch.isfinite(torch.tensor(list(part.values()))).all() for part in stats.values())
    increment = _field_of(local.predict_increment(T0 + (N_CONTEXT + 3) * DT, _means(_patch_values(local, 99, N_FORCINGS))))
    assert torch.isfinite(increment).all()


def test_forecaster_time_tokens_start_at_persistence_and_train():
    """token_len_time 2: the N_CONTEXT + 1 = 4 slots form 2 time tokens that share their weights, so
    the forecaster is smaller than the packed one; with local attention, the ring and ghost cells."""
    packed = _neighbour_trainer(forecaster=LOCAL)
    tokens = _neighbour_trainer(forecaster={**LOCAL, "token_len_time": 2})
    assert _n_parameters(tokens.model.forecaster) < _n_parameters(packed.model.forecaster)
    assert _n_parameters(tokens.model.reconstructor) == _n_parameters(packed.model.reconstructor)
    _train_patch(tokens, N_CONTEXT)
    increment = _field_of(tokens.predict_increment(T0 + N_CONTEXT * DT, _means(_patch_values(tokens, 99, N_FORCINGS))))
    assert increment.abs().max() < 1e-6  # closed gates: persistence
    before = [p.detach().clone() for p in tokens.model.forecaster.parameters()]
    stats = _train_patch(tokens, N_CONTEXT + 3)
    assert all(torch.isfinite(torch.tensor(list(part.values()))).all() for part in stats.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, tokens.model.forecaster.parameters()))


def test_token_overlap_needs_a_token_with_all_its_neighbours():
    pair = _globe()[0]["adjc"][0, :2]  # two backbone cells: neither has all its neighbours
    with pytest.raises(AssertionError, match="too small for token overlap"):
        _trainer(backbone=pair, reconstructor=OVERLAP)


def test_losses_and_logged_values_cover_the_owned_cells_only():
    trainer = _neighbour_trainer()
    levels = _levels(_patch_values(trainer, 0, NLEV))
    target = _levels(_patch_values(trainer, 1, NLEV))
    changed = {z: t.clone() for z, t in target.items()}
    for z, t in changed.items():
        t[:, :, :, N_OWNED * 4**z:] += 5.0  # the ghost cells
    total, parts = trainer._loss(levels, target)
    total_changed, parts_changed = trainer._loss(levels, changed)
    assert total == total_changed and parts == parts_changed
    assert trainer._mean_square(target) == trainer._mean_square(changed)
    everything = _neighbour_trainer(n_owned=None)
    assert everything._loss(levels, target)[0] != everything._loss(levels, changed)[0]
    for z in levels:
        expected = (levels[z] - target[z])[:, :, :, : N_OWNED * 4**z].square().mean()
        assert parts[z] == pytest.approx(float(expected), rel=1e-5)


def test_training_with_ghost_cells_and_replay_runs_end_to_end():
    trainer = _neighbour_trainer(reconstructor=OVERLAP, forecaster={**OVERLAP, "replay_seconds": 4 * DT, "replay_batch": 2})
    stats = _train_patch(trainer, N_CONTEXT + 3)
    assert all(torch.isfinite(torch.tensor(list(part.values()))).all() for part in stats.values())
    increment = _field_of(trainer.predict_increment(T0 + (N_CONTEXT + 3) * DT, _means(_patch_values(trainer, 99, N_FORCINGS))))
    assert increment.shape == (len(_patch_values(trainer, 0, NLEV)), NLEV)  # the plugin writes back the owned rows


# --- key/value memory (local forecaster, one time token) ----------------------------------------

MEMORY = {
    **LOCAL, "token_len_time": N_CONTEXT + 1, "memory_seconds": 20 * DT, "memory_initial_seconds": 20 * DT, "memory_topk": 4
}


@pytest.mark.parametrize("change", [{"attention": "global"}, {"token_len_time": 2}, {"memory_topk": 0}])
def test_memory_needs_local_attention_one_time_token_and_a_topk(change):
    with pytest.raises(ValueError, match="memory needs local attention, one time token per cell and topk >= 1"):
        _neighbour_trainer(forecaster={**MEMORY, **change})


def test_model_times_become_sample_steps():
    """The replay size, skip and span schedule and the memory span and skip are given in seconds; the
    memory keeps n_context + span steps, the live window's whole span."""
    times = {
        "replay_seconds": 10 * DT + 1, "replay_skip_seconds": 2 * DT, "replay_span_seconds": 30 * DT + 1,
        "replay_span_start_seconds": 5 * DT, "replay_span_warmup_seconds": 20 * DT, "memory_skip_seconds": 3 * DT,
    }
    trainer = _neighbour_trainer(forecaster={**MEMORY, **times})
    buffer, memory = trainer.replay_buffer, trainer.model.forecaster.memory
    assert (buffer.size, buffer.skip, buffer.final_span, buffer.span_start, buffer.span_ramp) == (10, 2, 30, 5, 20)
    assert (memory.size, memory.span, memory.skip) == (N_CONTEXT + 20, 20 * DT, 3)
    half = {"memory_seconds": DT / 2, "memory_initial_seconds": DT / 2}
    assert _neighbour_trainer(forecaster={**MEMORY, **half}).model.forecaster.memory is None


def test_memory_is_in_the_last_block_and_stores_each_cells_own_key():
    """The memory's windows are FieldSpaceNN's own 13-cell windows of the local attention, and the stored
    key of a cell is the key its own query meets in slot 0 of its window."""
    trainer = _neighbour_trainer(forecaster={**MEMORY, "n_blocks": 2})
    forecaster = trainer.model.forecaster
    _train_patch(trainer, N_CONTEXT + 1)
    layer = forecaster.blocks[-1].blocks[0].grid_layer_att
    assert torch.equal(forecaster.memory.window, layer.tokens_with_ring_0)
    assert forecaster.memory.window.shape[1] == 13
    seen = {}
    block = forecaster.blocks[-1].blocks[0]
    create_qkv = block.create_QKV
    block.create_QKV = lambda *a, **kw: seen.setdefault("qkv", create_qkv(*a, **kw))
    calls = []
    first = forecaster.blocks[0].blocks[0]
    first_create = first.create_QKV
    first.create_QKV = lambda *a, **kw: calls.append(1) or first_create(*a, **kw)
    _train_patch_from(trainer, N_CONTEXT + 1, N_CONTEXT + 2)
    _, _, k, v, _, _ = seen["qkv"]
    cells = forecaster.memory.window.shape[0]
    assert torch.equal(forecaster.live_kv[0], k[:cells, :, 0].detach().transpose(0, 1))
    assert forecaster.live_kv[0].shape == (4, cells, 4)  # heads (att_dim 16 / 4), cells, channels
    assert calls  # the first block runs FieldSpaceNN's own forward, through its own create_QKV


def _train_patch_from(trainer, start, stop):
    for k in range(start, stop):
        stats = trainer.train_step(_levels(_patch_values(trainer, k, NLEV)), _means(_patch_values(trainer, 50 + k, N_FORCINGS)), T0 + k * DT)
    return stats


def test_memory_changes_nothing_until_an_entry_is_visible():
    """The first entry is stamped with the first update's last context step; a window sees it once its
    first context step is later, from step 2 * N_CONTEXT on. Before, the losses and every weight equal
    those of the model without memory, bit for bit, and the gate stays at 0.5."""
    plain = {key: value for key, value in MEMORY.items() if not key.startswith("memory")}
    off = _neighbour_trainer(forecaster={**plain, "n_blocks": 2})
    on = _neighbour_trainer(forecaster={**MEMORY, "n_blocks": 2})
    for k in range(2 * N_CONTEXT + 1):
        s_off = _train_patch_from(off, k, k + 1)
        s_on = _train_patch_from(on, k, k + 1)
        if N_CONTEXT <= k < 2 * N_CONTEXT:
            assert {key: s_on[key] for key in s_off} == s_off, k
            expected = {"gate": 0.5, "scale": pytest.approx(10.0), "age_h": 0.0, "span_h": 20 * DT / 3600}
            assert s_on["memory"] == expected
            weights_on = on.model.state_dict()
            assert all(torch.equal(v, weights_on[key]) for key, v in off.model.state_dict().items()), k
    assert s_on["latent_mse"] != s_off["latent_mse"] and s_on["recon"] == s_off["recon"]
    # The window of step 2 * N_CONTEXT starts at step N_CONTEXT; the one visible entry ends at N_CONTEXT - 1.
    assert s_on["memory"]["age_h"] == pytest.approx((N_CONTEXT + 1) * DT / 3600)  # before the forecast time
    assert s_on["memory"]["gate"] != 0.5
    assert not on.model.forecaster.memory.keys.requires_grad


@pytest.mark.parametrize("k", [N_CONTEXT + 2, 2 * N_CONTEXT + 1])  # before and after the first entry is visible
def test_every_trainable_parameter_gets_a_gradient_with_memory(k):
    """DDP (find_unused_parameters=False) needs this, with and without visible entries."""
    trainer = _neighbour_trainer(forecaster={**MEMORY, "n_blocks": 2, "replay_seconds": 4 * DT})
    _train_patch(trainer, k)
    seen = {}
    for name, p in trainer.model.named_parameters():
        if p.requires_grad:
            p.register_hook(lambda g, name=name: seen.__setitem__(name, True))
    _train_patch_from(trainer, k, k + 1)
    trainable = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    assert "forecaster.memory_gate" in trainable and "forecaster.memory_log_scale" in trainable
    assert sorted(seen) == sorted(trainable)


def test_untrained_forecast_with_memory_is_persistence():
    trainer = _neighbour_trainer(forecaster={**MEMORY, "lr": 0.0, "memory_gate_lr": 0.0})
    _train_patch(trainer, 2 * N_CONTEXT + 2)
    k = 2 * N_CONTEXT + 2
    increment = _field_of(trainer.predict_increment(T0 + k * DT, _means(_patch_values(trainer, 99, N_FORCINGS))))
    assert trainer.model.forecaster.memory_age is not None  # the forecast read the memory
    assert increment.abs().max() < 1e-4


def test_only_the_live_window_reads_its_whole_memory_span():
    """The ring of n_context + span steps holds the whole span before the live window's context, and
    replayed windows (rows >= 1 of the batch) get the local attention alone: emptying the memory changes
    only row 0 of the forecast."""
    span = 3
    trainer = _neighbour_trainer(
        forecaster={
            **MEMORY, "memory_seconds": span * DT, "memory_initial_seconds": span * DT, "replay_seconds": 4 * DT,
            "replay_batch": 2,
        }
    )
    _train_patch(trainer, 2 * N_CONTEXT + span + 4)
    buffer, model, memory = trainer.replay_buffer, trainer.model, trainer.model.forecaster.memory
    context, forcings, seconds = buffer.context()
    stamps = memory.seconds[memory.visible(seconds[0])]
    assert sorted(stamps.tolist()) == [seconds[0] - j * DT for j in range(span, 0, -1)]
    live = Window(context, buffer.latest[1], append_slot(forcings, buffer.latest[2]), [*seconds, seconds[-1] + DT])
    batch = stack_windows([live, *buffer.sample()])
    with torch.no_grad():
        read = model.forecast(batch.context, batch.forcings, batch.seconds)
        memory.seconds.fill_(float("nan"))  # nothing visible
        local = model.forecast(batch.context, batch.forcings, batch.seconds)
    assert all(torch.equal(read[z][1:], local[z][1:]) for z in read)
    assert not all(torch.equal(read[z][:1], local[z][:1]) for z in read)


def test_memory_gate_learning_rate_ramps_up_from_the_first_update_that_reads_the_memory():
    trainer = _neighbour_trainer(
        forecaster={**MEMORY, "lr": 5e-4, "lr_warmup_seconds": 2 * DT, "memory_gate_lr_warmup_seconds": 4 * DT}
    )
    forecaster, seen = trainer.model.forecaster, []
    trainer.optimizer.register_step_pre_hook(
        lambda optimizer, *_: seen.append(([g["lr"] for g in optimizer.param_groups], forecaster.memory_age is not None))
    )
    _train_patch(trainer, 2 * N_CONTEXT + 5)
    reads = [read for _, read in seen]
    first = N_CONTEXT  # the update of step 2 * N_CONTEXT, the first whose window sees an entry
    assert reads == [False] * first + [True] * (len(seen) - first)
    assert [lrs[1] for lrs, _ in seen] == pytest.approx([2.5e-4] + [5e-4] * (len(seen) - 1))
    assert [lrs[2] for lrs, _ in seen] == pytest.approx([1e-2 * f for f in [0.25] * (first + 1) + [0.5, 0.75, 1.0, 1.0]])
    assert trainer.n_memory_updates == len(seen) - first


def test_memory_span_widens_linearly_from_the_first_update_that_reads_the_memory():
    """Span 2 steps at first, then +1 step per update that reads the memory, up to 6. Each live window
    reads the stored entries within the span, all of them while fewer are stored; the ring holds the
    whole final span."""
    span = {"memory_seconds": 6 * DT, "memory_initial_seconds": 2 * DT, "memory_span_warmup_seconds": 4 * DT}
    trainer = _neighbour_trainer(forecaster={**MEMORY, **span})
    buffer, forecaster, memory = trainer.replay_buffer, trainer.model.forecaster, trainer.model.forecaster.memory
    assert (memory.size, memory.span) == (N_CONTEXT + 6, 2 * DT)
    seen = []

    def record(*_):
        first = buffer.context()[2][0]
        stored = 0 if memory.seconds is None else int((memory.seconds < first).sum())
        read = 0 if memory.seconds is None else int(memory.visible(first).sum())
        seen.append((memory.span / DT, forecaster.memory_age is not None, stored, read))

    trainer.optimizer.register_step_pre_hook(record)
    stats = _train_patch(trainer, 2 * N_CONTEXT + 8)
    first = N_CONTEXT  # the first update that reads the memory, as with a fixed span
    assert [read for _, read, _, _ in seen] == [False] * first + [True] * (len(seen) - first)
    assert [s for s, _, _, _ in seen] == [2] * (first + 1) + [3, 4, 5, 6, 6, 6, 6]
    assert all(n_read == min(s, n_stored) for s, _, n_stored, n_read in seen)
    assert seen[-1][2:] == (7, 6)  # more is stored than the full span, which bounds the read
    assert stats["memory"]["span_h"] == 6 * DT / 3600


def test_memory_gate_and_scale_have_their_own_learning_rate_and_are_checkpointed():
    trainer = _neighbour_trainer(forecaster={**MEMORY, "lr": 2e-4, "memory_gate_lr": 1e-2})
    forecaster = trainer.model.forecaster
    groups = trainer.optimizer.param_groups
    assert [g["lr"] for g in groups] == [2e-4, 2e-4, 1e-2]
    assert [id(p) for p in groups[2]["params"]] == [id(forecaster.memory_gate), id(forecaster.memory_log_scale)]
    assert all(p is not forecaster.memory_gate and p is not forecaster.memory_log_scale for p in groups[1]["params"])
    _train_patch(trainer, 2 * N_CONTEXT + 2)
    restored = _neighbour_trainer(forecaster=MEMORY)
    restored.model.load_state_dict(trainer.model.state_dict())
    assert torch.equal(restored.model.forecaster.memory_gate, forecaster.memory_gate)
    assert "forecaster.memory_gate" not in _neighbour_trainer().model.state_dict()


def test_a_restarted_trainer_goes_on_exactly_as_the_uninterrupted_one(tmp_path):
    """What the plugin saves at an ICON checkpoint, the shared state and each rank's own stream state,
    through torch.save and a weights-only load into a new trainer: the following updates give the same
    losses, increments and weights as the trainer that was never stopped, bit for bit. The break falls
    inside every ramp, the replay span's included, and after the memory and replay have started."""
    forecaster = {
        **MEMORY, "n_blocks": 2, "replay_seconds": 8 * DT, "replay_batch": 2, "replay_skip_seconds": DT,
        "replay_span_seconds": 12 * DT, "replay_span_start_seconds": 8 * DT, "replay_span_warmup_seconds": 8 * DT,
        "memory_seconds": 8 * DT, "memory_initial_seconds": 2 * DT, "memory_span_warmup_seconds": 6 * DT,
        "memory_skip_seconds": DT, "lr_warmup_seconds": 12 * DT, "memory_gate_lr_warmup_seconds": 6 * DT,
    }
    reconstructor = {"lr_warmup_seconds": 12 * DT}
    whole = _neighbour_trainer(forecaster=forecaster, reconstructor=reconstructor)
    before = _neighbour_trainer(forecaster=forecaster, reconstructor=reconstructor)
    n_break, n_end = 2 * N_CONTEXT + 3, 2 * N_CONTEXT + 10
    _train_patch_from(whole, 0, n_break)
    _train_patch_from(before, 0, n_break)
    assert 0 < before.n_memory_updates < 6 and before.model.forecaster.memory.n_offered > 1
    assert list(before.replay_buffer.chunks) == [1]  # chunk 0 touches the skipped step
    path = tmp_path / "state.pt"
    torch.save({"shared": before.state_dict(), "own": before.stream_state_dict()}, path)
    state = torch.load(path, weights_only=True)

    after = _neighbour_trainer(forecaster=forecaster, reconstructor=reconstructor)
    after.load_state_dict(state["shared"])
    after.load_stream_state_dict(state["own"])
    for k in range(n_break, n_end):
        assert _train_patch_from(after, k, k + 1) == _train_patch_from(whole, k, k + 1), k
        forcings = _means(_patch_values(whole, 50 + k + 1, N_FORCINGS))
        increments = [t.predict_increment(T0 + (k + 1) * DT, forcings) for t in (whole, after)]
        assert all(torch.equal(a, b) for a, b in zip(increments[0].values(), increments[1].values(), strict=True))
    weights = after.model.state_dict()
    assert all(torch.equal(v, weights[key]) for key, v in whole.model.state_dict().items())
    assert after.n_memory_updates == whole.n_memory_updates
    assert list(after.replay_buffer.chunks) == list(whole.replay_buffer.chunks) == [1, 2]  # chunk 3 thinned out
