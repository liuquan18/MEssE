"""Tests for reconstructor_forecaster/trainer.py on the small test patch (rf_cases.py): the stream of sample
steps, the losses and their references, replay, the memory and the learning-rate warm-ups, and restarts."""

import pytest
import torch
from rf_cases import (
    DT,
    FIRST_READ,
    LATENT_LEVEL,
    N_CONTEXT,
    N_OWNED,
    NLEV,
    T0,
    ZOOMS,
    forcings,
    levels,
    make_trainer,
    n_fine,
    patch_backbone,
    predict,
    train,
)

REPLAY = {"seconds": 4 * DT, "batch": 2}


def test_context_fills_before_training_and_forecasting():
    trainer = make_trainer()
    for k in range(N_CONTEXT):
        assert trainer.train_step(levels(k), forcings(k), T0 + k * DT) == {}
        assert (predict(trainer, k + 1) is None) == (k < N_CONTEXT - 1)
    stats = train(trainer, N_CONTEXT, N_CONTEXT + 1)
    assert list(stats) == ["recon", "state_ms", "latent_mse", "latent_persist", "replay", "memory"]
    assert sorted(stats["recon"]) == sorted(stats["state_ms"]) == ZOOMS
    assert sorted(stats["latent_mse"]) == sorted(stats["latent_persist"]) == [0, LATENT_LEVEL]  # latent levels
    assert list(stats["memory"]) == ["gate", "scale", "age_h", "span_h"]


def test_untrained_forecast_is_persistence():
    trainer = make_trainer()
    train(trainer, 0, N_CONTEXT)
    increment = predict(trainer, N_CONTEXT)
    assert increment.shape == (n_fine(), NLEV)
    assert increment.abs().max() < 1e-4


def test_untrained_forecast_with_memory_is_persistence():
    trainer = make_trainer(forecaster={"lr": 0.0}, memory={"gate_lr": 0.0})
    train(trainer, 0, FIRST_READ + 2)
    assert trainer.model.forecaster.memory.n_reads == 2
    assert predict(trainer, FIRST_READ + 2).abs().max() < 1e-4


@pytest.mark.parametrize("replay", [{}, REPLAY])
def test_untrained_latent_loss_is_the_persistence_mse(replay):
    """An untrained forecaster returns the newest context latent, so its latent loss per level is the logged
    persistence reference, also over a replay batch."""
    stats = train(make_trainer(forecaster={"lr": 0.0}, memory={"gate_lr": 0.0}, replay=replay), 0, N_CONTEXT + 3)
    for zoom, value in stats["latent_mse"].items():
        assert value == pytest.approx(stats["latent_persist"][zoom], rel=1e-3), zoom


@pytest.mark.parametrize("k", [N_CONTEXT + 1, FIRST_READ + 1])  # before and after the first memory entry is visible
def test_every_trainable_parameter_gets_a_gradient_in_one_pass(k):
    """DDP (find_unused_parameters=False) needs this, with replay, with and without a memory read."""
    trainer = make_trainer(forecaster={"n_blocks": 2}, replay=REPLAY)
    train(trainer, 0, k)
    seen = set()
    for name, p in trainer.model.named_parameters():
        if p.requires_grad:
            p.register_hook(lambda g, name=name: seen.add(name))
    train(trainer, k, k + 1)
    trainable = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
    assert {"forecaster.memory.gate", "forecaster.memory.log_scale"} <= trainable
    assert any("CellForcingEmbedder" in n for n in trainable)
    assert seen == trainable


def test_frozen_copy_follows_the_reconstructor_slowly():
    trainer = make_trainer(reconstructor={"ema_decay": 0.9})
    train(trainer, 0, N_CONTEXT + 3)
    live = torch.cat([p.flatten() for p in trainer.model.reconstructor.parameters()])
    frozen = torch.cat([p.flatten() for p in trainer.model.frozen.module.parameters()])
    assert int(trainer.model.frozen.n_averaged) == 3
    assert not torch.equal(live, frozen)
    assert (live - frozen).abs().max() < 0.1


def test_replay_starts_with_the_second_update():
    """The first update has an empty buffer, so it equals training without replay; its window is the first
    chunk, stored afterwards."""
    off, on = make_trainer(), make_trainer(replay=REPLAY)
    for k in range(N_CONTEXT + 2):
        s_off, s_on = train(off, k, k + 1), train(on, k, k + 1)
        if k == N_CONTEXT:
            assert s_on.pop("replay")["chunks"] == s_off.pop("replay")["chunks"] == 0 and s_on == s_off
    assert s_on["latent_mse"] != s_off["latent_mse"]  # the second update draws chunk 0
    assert list(on.replay_buffer.chunks) == [0] and not off.replay_buffer.chunks
    assert len(on.replay_buffer.live) == len(off.replay_buffer.live) == N_CONTEXT


def test_forecaster_batch_is_the_new_window_plus_the_drawn_ones():
    """With a draw as large as the buffer, the batch of the update whose live window is the 4th chunk is
    exactly the 4 chunks in the replay buffer afterwards, so its persistence reference is their mean."""
    length = N_CONTEXT + 1
    trainer = make_trainer(replay={"seconds": 4 * length * DT, "batch": 10})
    stats = train(trainer, 0, 4 * length)
    windows = list(trainer.replay_buffer.chunks.values())
    assert list(trainer.replay_buffer.chunks) == [0, 1, 2, 3]
    assert stats["replay"] == {"span_d": 4 * length * DT / 86400, "chunks": 3}  # the live window joins afterwards
    for z, value in stats["latent_persist"].items():
        owned = [(w.target[z] - w.context[z][:, :, -1:])[:, :, :, : N_OWNED * 4**z] for w in windows]
        expected = sum(float(change.square().mean()) for change in owned) / 4
        assert value == pytest.approx(expected, rel=1e-5), z


def test_stored_window_holds_the_context_target_forcings_and_times():
    trainer = make_trainer(replay={"seconds": 4 * DT})
    train(trainer, 0, N_CONTEXT)
    context, _, _ = trainer.replay_buffer.context()
    train(trainer, N_CONTEXT, N_CONTEXT + 1)
    assert list(trainer.replay_buffer.chunks) == [0]
    window = trainer.replay_buffer.chunks[0]
    assert window.seconds == [T0 + k * DT for k in range(N_CONTEXT + 1)]
    assert all(torch.equal(window.context[z], context[z]) for z in context)
    _, cached, _ = trainer.replay_buffer.latest  # c̄_t, added after the update
    assert all(torch.equal(window.target[z], cached[z]) for z in cached)
    expected = [forcings(k)[LATENT_LEVEL] for k in range(N_CONTEXT + 1)]
    assert sorted(window.forcings) == [LATENT_LEVEL]  # forecaster forcings, on its latent zoom
    assert torch.equal(window.forcings[LATENT_LEVEL], torch.cat(expected, dim=1))


def test_forecast_slot_and_both_decodes_use_the_given_forcings():
    trainer = make_trainer()
    train(trainer, 0, N_CONTEXT)
    model = trainer.model
    decoded, decode = [], model.decode_frozen
    model.decode_frozen = lambda latent, f: decoded.append(f) or decode(latent, f)
    slots, forecast = [], model.forecast
    model.forecast = lambda batch: slots.append(batch.forcings) or forecast(batch)
    given = forcings(N_CONTEXT)
    increment = trainer.predict_increment(T0 + N_CONTEXT * DT, given)
    assert all(t.shape == levels(0)[z].shape for z, t in increment.items())
    assert len(decoded) == 2 and all(f is given for f in decoded)
    assert torch.equal(slots[0][LATENT_LEVEL][:, -1:], given[LATENT_LEVEL])  # the forecast slot


def test_persistence_forecast_gives_exactly_zero_increment():
    """If the forecaster returns the latest latent, the two decodes see the same input with the same forcings,
    so nothing the decoder does with them can leak into the increment."""
    trainer = make_trainer()
    train(trainer, 0, N_CONTEXT)
    _, latest, _ = trainer.replay_buffer.latest
    trainer.model.forecast = lambda batch: dict(latest)
    assert torch.equal(predict(trainer, N_CONTEXT), torch.zeros(n_fine(), NLEV))


def test_each_param_groups_learning_rate_ramps_up_over_its_own_warmup():
    """The reconstructor's and the forecaster's from the first update, the memory's from the first update
    that reads the memory."""
    trainer = make_trainer(
        reconstructor={"lr": 1e-3, "lr_warmup_seconds": 4 * DT},
        forecaster={"lr": 5e-4, "lr_warmup_seconds": 2 * DT},
        memory={"gate_lr_warmup_seconds": 4 * DT},
    )
    memory, seen = trainer.model.forecaster.memory, []
    trainer.optimizer.register_step_pre_hook(
        lambda optimizer, *_: seen.append(([g["lr"] for g in optimizer.param_groups], memory.age is not None))
    )
    train(trainer, 0, FIRST_READ + 5)
    first = FIRST_READ - N_CONTEXT  # updates before the first one that reads the memory
    assert [read for _, read in seen] == [False] * first + [True] * (len(seen) - first)
    assert [lrs[0] for lrs, _ in seen] == pytest.approx([1e-3 * f for f in (0.25, 0.5, 0.75, 1, 1, 1, 1, 1)])
    assert [lrs[1] for lrs, _ in seen] == pytest.approx([5e-4 * f for f in (0.5, 1, 1, 1, 1, 1, 1, 1)])
    assert [lrs[2] for lrs, _ in seen] == pytest.approx([1e-2 * f for f in [0.25] * (first + 1) + [0.5, 0.75, 1, 1]])


def test_reconstructor_does_not_depend_on_the_forecasters_training():
    """The split over many updates, not one backward: a forecaster that learns (with replay and memory) and one
    that does not leave the reconstructor and its frozen copy the same, bit for bit."""
    learning = make_trainer(replay=REPLAY)
    static = make_trainer(forecaster={"lr": 0.0}, memory={"gate_lr": 0.0})
    initial = {k: v.clone() for k, v in learning.model.forecaster.state_dict().items()}
    train(learning, 0, FIRST_READ + 3)
    train(static, 0, FIRST_READ + 3)
    for module in ("reconstructor", "frozen"):
        a, b = getattr(learning.model, module).state_dict(), getattr(static.model, module).state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a), module
    assert not all(torch.equal(learning.model.forecaster.state_dict()[k], v) for k, v in initial.items())
    assert all(torch.equal(static.model.forecaster.state_dict()[k], v) for k, v in initial.items())


def test_losses_and_logged_values_cover_the_owned_cells_only():
    trainer = make_trainer()
    output, target = levels(0), levels(1)
    changed = {z: t.clone() for z, t in target.items()}
    for z, t in changed.items():
        t[:, :, :, N_OWNED * 4**z:] += 5.0  # the ghost cells
    total, parts = trainer._loss(output, target)
    total_changed, parts_changed = trainer._loss(output, changed)
    assert total == total_changed and parts == parts_changed
    assert trainer._mean_square(target) == trainer._mean_square(changed)
    everything = make_trainer(n_owned=len(patch_backbone()))
    assert everything._loss(output, target)[0] != everything._loss(output, changed)[0]
    for z in output:
        expected = (output[z] - target[z])[:, :, :, : N_OWNED * 4**z].square().mean()
        assert parts[z] == pytest.approx(float(expected), rel=1e-5)


def test_memory_changes_nothing_until_an_entry_is_visible():
    """The first entry is stamped with the first update's last context step; a window sees it once its first
    context step is later, from step FIRST_READ on. Before, the losses and every weight equal those of a
    memory that never stores, bit for bit, and the gate stays at 0.5."""
    never = make_trainer(forecaster={"n_blocks": 2}, memory={"skip_seconds": 1e6})
    on = make_trainer(forecaster={"n_blocks": 2})
    for k in range(FIRST_READ + 1):
        s_never, s_on = train(never, k, k + 1), train(on, k, k + 1)
        if N_CONTEXT <= k < FIRST_READ:
            assert s_on == s_never, k
            assert s_on["memory"] == {"gate": 0.5, "scale": pytest.approx(10.0), "age_h": 0.0, "span_h": 20 * DT / 3600}
            weights = on.model.state_dict()
            assert all(torch.equal(v, weights[key]) for key, v in never.model.state_dict().items()), k
    assert s_on["latent_mse"] != s_never["latent_mse"] and s_on["recon"] == s_never["recon"]
    # The window of step FIRST_READ starts at step N_CONTEXT; the one visible entry ends at N_CONTEXT - 1.
    assert s_on["memory"]["age_h"] == pytest.approx((N_CONTEXT + 1) * DT / 3600)  # before the forecast time
    assert s_on["memory"]["gate"] != 0.5


def test_memory_span_widens_from_the_first_update_that_reads_the_memory():
    """Span 2 steps at first, then +1 step per update that reads the memory, up to 6; the ring holds the whole
    final span before the live window's context."""
    trainer = make_trainer(memory={"seconds": 6 * DT, "initial_seconds": 2 * DT, "span_warmup_seconds": 4 * DT})
    assert len(trainer.model.forecaster.memory.seconds) == N_CONTEXT + 6
    train(trainer, 0, N_CONTEXT)
    logged = [train(trainer, k, k + 1)["memory"] for k in range(N_CONTEXT, FIRST_READ + 8)]
    first = FIRST_READ - N_CONTEXT  # the first update that reads the memory, as with a fixed span
    assert [m["age_h"] > 0 for m in logged] == [False] * first + [True] * (len(logged) - first)
    assert [round(m["span_h"] * 3600 / DT) for m in logged] == [2] * (first + 1) + [3, 4, 5, 6, 6, 6, 6]


def test_a_restarted_trainer_goes_on_exactly_as_the_uninterrupted_one(tmp_path):
    """What the plugin saves at an ICON checkpoint, the shared state and each rank's own stream state, through
    torch.save and a weights-only load into a new trainer: the following updates give the same losses,
    increments and weights as the trainer that was never stopped, bit for bit. The break falls inside every
    ramp, the replay span's included, and after the memory and replay have started."""
    sections = {
        "reconstructor": {"lr_warmup_seconds": 12 * DT},
        "forecaster": {"n_blocks": 2, "lr_warmup_seconds": 12 * DT},
        "replay": {
            "seconds": 8 * DT, "batch": 2, "skip_seconds": DT, "span_seconds": 12 * DT, "span_start_seconds": 8 * DT,
            "span_warmup_seconds": 8 * DT,
        },
        "memory": {
            "seconds": 8 * DT, "initial_seconds": 2 * DT, "span_warmup_seconds": 6 * DT, "skip_seconds": DT,
            "gate_lr_warmup_seconds": 6 * DT,
        },
    }
    whole, before = make_trainer(**sections), make_trainer(**sections)
    n_break, n_end = FIRST_READ + 3, FIRST_READ + 10
    train(whole, 0, n_break)
    train(before, 0, n_break)
    memory = before.model.forecaster.memory
    assert 0 < memory.n_reads < 6 and memory.n_offered > 1
    assert list(before.replay_buffer.chunks) == [1]  # chunk 0 touches the skipped step
    path = tmp_path / "state.pt"
    torch.save({"shared": before.state_dict(), "own": before.stream_state_dict()}, path)
    state = torch.load(path, weights_only=True)

    after = make_trainer(**sections)
    after.load_state_dict(state["shared"])
    after.load_stream_state_dict(state["own"])
    for k in range(n_break, n_end):
        assert train(after, k, k + 1) == train(whole, k, k + 1), k
        increments = [t.predict_increment(T0 + (k + 1) * DT, forcings(k + 1)) for t in (whole, after)]
        assert all(torch.equal(a, b) for a, b in zip(increments[0].values(), increments[1].values(), strict=True))
    weights = after.model.state_dict()
    assert all(torch.equal(v, weights[key]) for key, v in whole.model.state_dict().items())
    assert after.model.forecaster.memory.n_reads == whole.model.forecaster.memory.n_reads
    assert list(after.replay_buffer.chunks) == list(whole.replay_buffer.chunks) == [1, 2]  # chunk 3 thinned out
