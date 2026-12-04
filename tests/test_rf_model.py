"""Tests for reconstructor_forecaster/model.py on the small test patch (rf_cases.py): the staged compression,
what each model sees, the memory in the last forecaster block, and that no gradient crosses between the models."""

import pytest
import torch
import torch.nn.functional as F
from fieldspacenn.src.models.mg_transformer.mg_base_model import MG_base_model, create_encoder_decoder_block
from icosahedron import icosahedral_mgrid
from rf_cases import (
    DT,
    FIRST_READ,
    INSOLATION,
    LATENT_LEVEL,
    N_CONTEXT,
    N_FORCINGS,
    SMALL,
    T0,
    ZOOMS,
    forcings,
    globe,
    levels,
    make_trainer,
    predict,
    train,
)

from messe.reconstructor_forecaster.icon_tokenizer import sample_configs
from messe.reconstructor_forecaster.latent_replay import Window, stack_windows
from messe.reconstructor_forecaster.model import BlockConfigs, autoencoder_configs

CONFIGS = BlockConfigs(SMALL.blocks, n_forcings=1)


@pytest.mark.parametrize("latent_zoom, latent", [(2, {0: 1, 2: 4}), (3, {0: 1, 2: 1, 3: 4})])
def test_latent_levels_and_channels(latent_zoom, latent):
    *_, latent_features = autoencoder_configs(ZOOMS, latent_zoom, 4, 4, 1, CONFIGS)
    assert latent_features == latent


def test_inner_channels_widen_the_intermediate_level_only():
    """Latent 4 channels at zoom 2, the intermediate zoom 3 with 6: the encoder folds r8 into 6 channels at
    zoom 3, then into 4 at zoom 2; the decoder mirrors it; the latent and a full round trip keep their shapes."""
    encoder, decoder, latent = autoencoder_configs(ZOOMS, 2, 4, 6, 1, CONFIGS)
    assert latent == {0: 1, 2: 4}
    assert [encoder[k].target_features for k in ("compress_0", "compress_1")] == [6, 4]
    assert decoder["decompress_1"].target_features == {2: 1, 3: 6}
    model = make_trainer(reconstructor={"inner_channels": 6}).model
    with torch.no_grad():
        c = model.encode_frozen(levels(0), forcings(0))
        out = model.decode_frozen(c, forcings(0))
    assert {z: t.shape[-1] for z, t in c.items()} == {0: 1, 2: 4}
    assert all(out[z].shape == levels(0)[z].shape for z in ZOOMS)


def _open_gates(module):
    """Random weights: the residual gates, near zero at init, are open, so every block changes its input."""
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, 0.3)


def test_one_block_reaches_three_rings_of_neighbours():
    """A token's keys and values hold the ring of cells around it (token overlap), it attends to itself and
    its 12 neighbours, and its update reaches its ring: a change in one token's cells changes exactly the
    tokens within 3 rings of neighbours, 68 of the test globe's 320."""
    mgrid = icosahedral_mgrid(n_zooms=2, n_levels=3)  # zoom 0: 320 tokens, zoom 1: 1280 cells
    torch.manual_seed(0)
    block = create_encoder_decoder_block(
        CONFIGS.attention([0, 1]), [0, 1], [1, 1], [1], grid_layers=MG_base_model(mgrid).grid_layers,
        n_head_channels=SMALL.blocks.n_head_channels,
    )
    _open_gates(block)

    def run(x):
        emb = {"TimeEmbedder": {z: torch.zeros(1, 1) for z in (0, 1)}, "CellForcingEmbedder": {1: torch.zeros(1, 1, 1280, 1)}}
        with torch.no_grad():
            return block([{z: t.clone() for z, t in x.items()}], sample_configs=sample_configs(1, 0, [0, 1]), emb_groups=[emb])[0]

    adjc = mgrid[0]["adjc"]
    token = int(torch.nonzero(~mgrid[0]["adjc_mask"].any(1))[0])  # a token with all 12 neighbours
    x = {z: torch.randn(1, 1, 1, 320 * 4**z, 1, 1) for z in (0, 1)}
    changed = {z: t.clone() for z, t in x.items()}
    for z, t in changed.items():  # random: a constant shift is removed by the layer norm before q, k, v
        t[0, 0, 0, token * 4**z: (token + 1) * 4**z] += torch.randn(4**z, 1, 1)
    a, b = run(x), run(changed)
    reached = {int(cell) // 4**z for z in (0, 1) for cell in torch.nonzero(a[z].view(-1) != b[z].view(-1))}
    rings = torch.tensor([token])
    for _ in range(3):
        rings = adjc[rings].unique()
    assert reached == set(rings.tolist()) and len(reached) == 68


def test_without_visible_entries_the_forecaster_is_fieldspacenns_own_blocks():
    """The last block repeats `FieldSpaceAttentionModule.forward` with the memory's attention. With nothing
    visible, the forecast equals that of FieldSpaceNN's own blocks, bit for bit."""
    trainer = make_trainer(forecaster={"n_blocks": 2})
    train(trainer, 0, N_CONTEXT)  # fills the context; no update, nothing stored
    model, forecaster = trainer.model.eval(), trainer.model.forecaster
    _open_gates(forecaster.blocks)
    window = trainer.replay_buffer.window({}, model.forecaster_forcings(forcings(N_CONTEXT)), T0 + N_CONTEXT * DT)
    batch = stack_windows([window])
    with torch.no_grad():
        ours = model.forecast(batch)
        x = [{z: torch.cat([c, c[:, :, -1:]], dim=2) for z, c in batch.context.items()}]  # + the future slot
        emb = model.emb(batch.seconds, batch.forcings)
        for block in forecaster.blocks:
            x = block(x, sample_configs=forecaster.sample_configs, emb_groups=[emb])
    assert all(torch.equal(ours[z], x[0][z][:, :, -1:]) for z in ours)
    assert not any(torch.equal(ours[z], batch.context[z][:, :, -1:]) for z in ours)  # not persistence


def test_token_overlap_needs_a_token_with_all_its_neighbours():
    pair = globe()[0]["adjc"][0, :2]  # two backbone cells: neither has all its neighbours
    with pytest.raises(AssertionError, match="too small for token overlap"):
        make_trainer(backbone=pair)


def _forward(trainer, k=N_CONTEXT):
    """The training pass at sample step k on the live window, with the forcing levels made leaves that
    collect gradients."""
    model = trainer.model
    step_forcings = {z: f.clone().requires_grad_() for z, f in forcings(k).items()}
    window = trainer.replay_buffer.window({}, model.forecaster_forcings(step_forcings), T0 + k * DT)
    window = window._replace(forcings={z: f.detach().requires_grad_() for z, f in window.forcings.items()})
    recon, forecast = model(levels(k), step_forcings, stack_windows([window]))
    return recon, forecast, step_forcings, window.forcings


def test_models_are_trained_independently():
    """The forecast loss never reaches the reconstructor, the reconstruction loss never reaches the
    forecaster, and the frozen copy gets no gradient."""
    trainer = make_trainer()
    train(trainer, 0, N_CONTEXT)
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


def test_reconstructor_sees_every_forcing_but_the_insolation():
    """The gates start near zero, so the dependence on the forcings is tiny but present: at the finest zoom
    of every reconstructor block, never on the insolation."""
    trainer = make_trainer()
    train(trainer, 0, N_CONTEXT)
    recon, _, step_forcings, _ = _forward(trainer)
    sum(r.sum() for r in recon.values()).backward()
    for zoom, f in step_forcings.items():
        if zoom in (2, 3, 4):
            assert all(f.grad[..., c].abs().sum() > 0 for c in range(N_FORCINGS) if c != INSOLATION), zoom
        assert f.grad is None or not f.grad[..., INSOLATION].any(), zoom


def test_forecaster_sees_every_forcing_of_every_slot_on_its_latent_zoom():
    trainer = make_trainer()
    train(trainer, 0, N_CONTEXT)
    _, forecast, _, window_forcings = _forward(trainer)
    assert sorted(window_forcings) == [LATENT_LEVEL]
    sum(f.sum() for f in forecast.values()).backward()
    grad = window_forcings[LATENT_LEVEL].grad
    assert grad.shape[1] == N_CONTEXT + 1  # context steps, then the forecast slot
    assert all(grad[:, slot, :, c].abs().sum() > 0 for slot in range(N_CONTEXT + 1) for c in range(N_FORCINGS))


def test_the_reconstructor_gets_a_constant_time_and_the_forecaster_the_valid_times():
    trainer = make_trainer()
    model = trainer.model
    assert all(not days.any() for days in model.reconstructor_emb(forcings(0))["TimeEmbedder"].values())
    train(trainer, 0, N_CONTEXT)
    seen, forward = [], model.forecaster.forward
    model.forecaster.forward = lambda context, emb, times: seen.append(emb["TimeEmbedder"][0].clone()) or forward(context, emb, times)
    predict(trainer, N_CONTEXT)
    expected = torch.tensor([[(T0 + k * DT) / 86400 for k in range(N_CONTEXT + 1)]])
    assert torch.allclose(seen[0], expected)  # context times then the forecast time, in days


def test_batched_forecast_matches_the_single_window_forecast():
    """Window 0 of a batch, which also reads the memory, is forecast as on its own."""
    trainer = make_trainer()
    train(trainer, 0, FIRST_READ + 1)
    model = trainer.model.eval()
    window = trainer.replay_buffer.window({}, model.forecaster_forcings(forcings(FIRST_READ + 1)), T0 + (FIRST_READ + 1) * DT)
    torch.manual_seed(5)
    other = Window(
        {z: torch.randn_like(c) for z, c in window.context.items()},
        {},
        {z: torch.randn_like(f) for z, f in window.forcings.items()},
        [s + 3600 for s in window.seconds],
    )
    with torch.no_grad():
        single = model.forecast(stack_windows([window]))
        batch = model.forecast(stack_windows([window, other, window]))
    for z in single:
        assert batch[z].shape[0] == 3
        assert torch.allclose(batch[z][:1], single[z], atol=1e-5), z


def test_the_last_block_stores_each_cells_own_key_and_value_of_the_live_window():
    """The memory's windows are FieldSpaceNN's own 13-cell windows of the local attention, and an update stores
    for each cell the key and value its own query meets in slot 0 of its window, stamped with the window's
    last context step."""
    trainer = make_trainer(forecaster={"n_blocks": 2})
    forecaster = trainer.model.forecaster
    memory, block = forecaster.memory, forecaster.blocks[-1].blocks[0]
    assert torch.equal(memory.window, block.grid_layer_att.tokens_with_ring_0)
    assert memory.window.shape[1] == 13
    train(trainer, 0, N_CONTEXT)
    seen, create_qkv = [], block.create_QKV
    block.create_QKV = lambda *a, **kw: seen.append(create_qkv(*a, **kw)) or seen[-1]
    train(trainer, N_CONTEXT, N_CONTEXT + 1)  # the first update
    (_, _, k, v, _, _), = seen
    cells = len(memory.window)
    assert torch.equal(memory.keys[0], F.normalize(k[:cells, :, 0].transpose(0, 1), dim=-1))
    assert torch.equal(memory.values[0], v[:cells, :, 0].transpose(0, 1))
    assert memory.seconds[0] == T0 + (N_CONTEXT - 1) * DT and memory.n_offered == 1


def test_only_the_live_window_reads_the_memory():
    """Emptying the memory changes only row 0 of a batched forecast; the replayed rows get the local attention
    alone."""
    trainer = make_trainer(replay={"seconds": 4 * DT, "batch": 2})
    train(trainer, 0, FIRST_READ + 4)
    buffer, model, memory = trainer.replay_buffer, trainer.model.eval(), trainer.model.forecaster.memory
    seconds, latest, latest_forcings = buffer.latest
    batch = stack_windows([buffer.window(latest, latest_forcings, seconds + DT), *buffer.sample()])
    assert len(batch.seconds) > 1
    with torch.no_grad():
        read = model.forecast(batch)
        memory.seconds.fill_(float("nan"))  # nothing visible
        local = model.forecast(batch)
    assert all(torch.equal(read[z][1:], local[z][1:]) for z in read)
    assert not all(torch.equal(read[z][:1], local[z][:1]) for z in read)
