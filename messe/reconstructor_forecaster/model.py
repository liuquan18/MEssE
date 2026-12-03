"""Online RECONSTRUCTOR + FORECASTER on one rank's patch (`.claude/schematic.pdf`).

x is the field, c = E(x) its latent, ĉ a forecast, D the decoder; a bar (c̄ = Ē(x)) marks
the frozen copy, an exponential moving average of the reconstructor; h are the forcings.
Fields and forcings come as levels (`IconTokenizer`): zoom z = R2B level - backbone level.

RECONSTRUCTOR  x_t -> E(.|h_t) -> c_t -> D(.|h_t), FieldSpaceNN's `MG_AutoEncoder`: each residual
    level finer than the latent level is folded into the next coarser one. Trained with
    L_recon = per-level MSE(D(E(x_t)), x_t).
FORECASTER     c̄_{t-H} .. c̄_{t-1} -> ĉ_t, FieldSpaceNN attention blocks on the latent levels.
    Trained with L_latent = per-level MSE(ĉ_t, c̄_t) over the live window and chunks (whole windows)
    drawn from the replay buffer. The plugin writes D̄(ĉ_{t+1}) - D̄(c̄_t) to ICON.

The forecaster's loss never reaches the reconstructor; the frozen copy encodes every latent the
forecaster sees, so its latent space moves slowly. The forcings are not compressed: every block
embeds each cell's forcings at its finest zoom and modulates its tokens with them (AdaLN), so
the latent codes only what they do not explain. Ghost tokens after the first ``n_owned`` are seen
by the blocks but left out of the losses and the logged values.
"""

import itertools
import math
from dataclasses import asdict, dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from fieldspacenn.src.models.mg_autoencoder.mg_autoencoder import MG_AutoEncoder
from fieldspacenn.src.models.mg_transformer.mg_base_model import create_encoder_decoder_block
from fieldspacenn.src.modules.embedding import embedder as fs_embedder
from fieldspacenn.src.modules.field_space.field_space_attention import FieldSpaceAttentionConfig
from fieldspacenn.src.modules.field_space.field_space_layer import FieldSpaceLayerConfig
from fieldspacenn.src.modules.grids.grid_layer import tokens_with_ring
from fieldspacenn.src.utils.losses import MGMultiLoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from messe.reconstructor_forecaster.config import BlocksConfig, Config, ForecasterConfig, ReconstructorConfig
from messe.reconstructor_forecaster.icon_tokenizer import Forcings, Levels, sample_configs
from messe.reconstructor_forecaster.kv_memory import KVMemory
from messe.reconstructor_forecaster.latent_replay import ReplayBuffer, Window, append_slot, stack_windows

# FieldSpaceNN's TimeEmbedder periods [days] without the 7-day one
_TIME_SCALES_DAYS = [1.0, 30.4375, 365.25]


class CellForcingEmbedder(fs_embedder.StaticVariableEmbedder):
    """`StaticVariableEmbedder` without its neighbourhood, which assumes the whole globe.
    Input: the forcings at the block's zoom, (b, t, n_zoom, n_forcings)."""

    def __init__(self, name, in_channels, embed_dim, zoom, **kwargs):
        super().__init__(name, in_channels, embed_dim, zoom)

    def forward(self, forcings: Forcings, **kwargs) -> torch.Tensor:
        return self.embedding_fn(forcings[self.zoom])


fs_embedder.CellForcingEmbedder = CellForcingEmbedder  # FieldSpaceNN finds embedders by name in its module


@dataclass(frozen=True)
class BlockConfigs:
    """FieldSpaceNN ``ext`` block configs of one model: tokens on the backbone, conditioned on
    time and ``n_forcings`` forcings. ``token_overlap_space``: a token also holds the cells
    around its backbone cell. ``scope``: a token attends to all tokens of the patch ("global")
    or to itself and its 12 neighbours ("local")."""

    att_dim: int
    n_head_channels: int
    hidden_dim: int
    embed_dim: int
    n_forcings: int
    token_overlap_space: bool = False
    scope: str = "global"

    @classmethod
    def of(cls, blocks: BlocksConfig, model: ReconstructorConfig | ForecasterConfig, n_forcings: int) -> "BlockConfigs":
        """The block configs of the model whose config section is ``model``."""
        return cls(**asdict(blocks), n_forcings=n_forcings, token_overlap_space=model.token_overlap_space, scope=model.attention)

    def embedding(self, zoom: int) -> dict:
        """The time embedding plus, with forcings, their embedding at ``zoom``, summed."""
        confs = {
            "TimeEmbedder": {
                "in_channels": 1,
                "embed_dim": self.embed_dim,
                "time_scales": _TIME_SCALES_DAYS,
                "time_min": 0.0,
                "time_max": 1.0,
                "use_linear": False,
                "shared": False,  # FieldSpaceNN's shared-embedder cache is process-wide
            },
            "CellForcingEmbedder": {"in_channels": self.n_forcings, "embed_dim": self.embed_dim, "shared": False},
        }
        names = list(confs)[: 1 + bool(self.n_forcings)]
        return {"embed_names": names, "embed_mode": "sum", "embed_confs": confs, "input_zoom": zoom}

    def attention(self, zooms, token_len_time: int = 1) -> FieldSpaceAttentionConfig:
        seq_len_zoom, seq_overlap_space = (0, True) if self.scope == "local" else (-1, False)
        return FieldSpaceAttentionConfig(
            token_zoom=0,
            q_zooms=list(zooms),
            kv_zooms=list(zooms),
            att_dim=self.att_dim,
            n_head_channels=self.n_head_channels,
            token_len_time=token_len_time,
            token_overlap_space=self.token_overlap_space,
            seq_len_zoom=seq_len_zoom,
            seq_overlap_space=seq_overlap_space,
            embed_confs=self.embedding(max(zooms)),
            block_type="ext",
        )

    def field_layer(self, in_zooms, target_zooms, field_zoom, out_zooms, target_features) -> FieldSpaceLayerConfig:
        return FieldSpaceLayerConfig(
            in_zooms=in_zooms,
            target_zooms=target_zooms,
            field_zoom=field_zoom,
            out_zooms=out_zooms,
            target_features=target_features,
            type="mlp",
            block_type="ext",
            hidden_dim=self.hidden_dim,
        )


def autoencoder_configs(
    zooms: list[int], latent_zoom: int, channels: int, n_blocks: int, configs: BlockConfigs, inner_channels=None
):
    """Encoder and decoder block configs of the staged compression and the channels of every
    latent level. Stage by stage the finest residual level is folded into the next coarser one,
    down to ``latent_zoom`` (``channels``; the levels in between get ``inner_channels``), with
    ``n_blocks`` attention blocks around each stage."""
    inner_channels = inner_channels or channels
    stages = [(fine, parent) for parent, fine in itertools.pairwise(zooms[1:]) if fine > latent_zoom][::-1]
    zooms = list(zooms)
    encoder = {f"att_in_{i}": configs.attention(zooms) for i in range(n_blocks)}
    for s, (fine, parent) in enumerate(stages):
        zooms.remove(fine)
        target = channels if s == len(stages) - 1 else inner_channels
        encoder[f"compress_{s}"] = configs.field_layer([parent, fine], [parent], parent, list(zooms), target)
        encoder.update({f"att_{s}_{i}": configs.attention(zooms) for i in range(n_blocks)})
    latent_features = {z: channels if z in dict(stages).values() else 1 for z in zooms}
    decoder = {f"latent_att_{i}": configs.attention(zooms) for i in range(n_blocks)}
    for s, (fine, parent) in reversed(list(enumerate(stages))):
        zooms = sorted([*zooms, fine])
        fine_channels = inner_channels if s > 0 else 1
        decoder[f"decompress_{s}"] = configs.field_layer(
            [parent], [parent, fine], parent, list(zooms), {parent: 1, fine: fine_channels}
        )
        decoder.update({f"att_{s}_{i}": configs.attention(zooms) for i in range(n_blocks)})
    return encoder, decoder, latent_features


class Reconstructor(nn.Module):
    def __init__(self, mgrids, zooms, latent_zoom, channels, n_blocks, configs: BlockConfigs, inner_channels=None):
        super().__init__()
        encoder, decoder, self.latent_features = autoencoder_configs(
            zooms, latent_zoom, channels, n_blocks, configs, inner_channels
        )
        self.ae = MG_AutoEncoder(
            mgrids=mgrids,
            in_zooms=zooms,
            encoder_block_configs=encoder,
            decoder_block_configs=decoder,
            n_head_channels=configs.n_head_channels,
        )
        self.sample_configs = sample_configs(1, 0, range(len(mgrids)))

    # FieldSpaceNN blocks write their outputs into the input dict, so they get copies.
    def encode(self, levels: Levels, emb) -> Levels:
        return self.ae.ae_encode([dict(levels)], sample_configs=self.sample_configs, emb_groups=[emb])[0]

    def decode(self, latent: Levels, emb) -> Levels:
        return self.ae.ae_decode([dict(latent)], sample_configs=self.sample_configs, emb_groups=[emb])[0]


class Forecaster(nn.Module):
    """Attention blocks over the ``n_context`` context latents plus a future slot (a copy of
    the newest), whose output is the forecast. A token is one backbone cell and
    ``token_len_time`` slots (default: all). The gates start near zero, so the untrained
    forecast is persistence. ``memory`` (`KVMemory` keywords but the window) gives the last
    block a key/value memory, which only window 0 reads and :meth:`remember` fills with the
    latest pass's live window."""

    def __init__(
        self,
        grid_layers,
        latent_features: dict[int, int],
        n_context: int,
        n_blocks: int,
        configs: BlockConfigs,
        token_len_time: int | None = None,
        memory: dict | None = None,
    ):
        super().__init__()
        token_len_time = n_context + 1 if token_len_time is None else token_len_time
        if token_len_time < 1 or (n_context + 1) % token_len_time:
            raise ValueError(f"token_len_time {token_len_time} must divide n_context + 1 = {n_context + 1}")
        zooms = sorted(latent_features)
        self.blocks = nn.ModuleList(
            create_encoder_decoder_block(
                configs.attention(zooms, token_len_time=token_len_time),
                zooms,
                [latent_features[z] for z in zooms],
                [1],
                grid_layers=grid_layers,
                n_head_channels=configs.n_head_channels,
            )
            for _ in range(n_blocks)
        )
        self.sample_configs = sample_configs(n_context, 1, range(len(grid_layers)))
        self.memory, self.live_kv, self.memory_age = None, None, None
        if memory:
            if token_len_time != n_context + 1 or configs.scope != "local" or memory["topk"] < 1:
                raise ValueError("the key/value memory needs local attention, one time token per cell and topk >= 1")
            layer = self.blocks[-1].blocks[0].grid_layer_att
            self.memory = KVMemory(**memory, window=tokens_with_ring(layer.adjc, layer.adjc_mask, 1))
            heads = configs.att_dim // configs.n_head_channels
            self.memory_gate = nn.Parameter(torch.zeros(heads))
            self.memory_log_scale = nn.Parameter(torch.full((heads,), math.log(10.0)))

    def forward(self, context: Levels, emb, times=None) -> Levels:
        """``times``: valid times of the context steps then the forecast, one row per window
        (only the memory needs them, and only window 0's)."""
        x = [{z: torch.cat([c, c[:, :, -1:]], dim=2) for z, c in context.items()}]
        for i, block in enumerate(self.blocks):
            if self.memory is not None and i == len(self.blocks) - 1:
                x = self._block_with_memory(block, x, emb, times)
            else:
                x = block(x, sample_configs=self.sample_configs, emb_groups=[emb])
        return {z: t[:, :, -1:] for z, t in x[0].items()}

    def _block_with_memory(self, module, x, emb, times):
        """`FieldSpaceAttentionModule.forward` for its one group, with the memory in the attention."""
        block = module.blocks[0]
        x_base, q, k, v, _, shape = block.create_QKV(x[0], emb=emb, sample_configs=self.sample_configs)
        out, self.memory_age = self.memory.attend(q, k, v, times[0], self.memory_gate, self.memory_log_scale)
        cells = self.memory.window.shape[0]
        self.live_kv = [t[:cells, :, 0].detach().transpose(0, 1) for t in (k, v)]  # own cells of window 0
        x_zooms = block.forward_mlp(x[0], x_base, out, shape, emb=emb, sample_configs=self.sample_configs)
        return [{z: x_zooms[z] for z in module.out_zooms}]

    def remember(self, seconds: float) -> None:
        """Stores the latest pass's live keys and values; ``seconds``: its last context step."""
        self.memory.write(*self.live_kv, seconds)


class ReconstructorForecaster(nn.Module):
    """Both models and the frozen (EMA) copy of the reconstructor."""

    def __init__(self, mgrids, config: Config, memory: dict | None = None):
        super().__init__()
        levels, r, f, forcings = config.grid.levels, config.reconstructor, config.forecaster, config.forcings
        self.zooms = [level - levels[0] for level in levels]
        self.all_zooms = list(range(len(mgrids)))
        self.reconstructor_time = r.time_input
        self.reconstructor_forcings = forcings.reconstructor_columns
        self.reconstructor = Reconstructor(
            mgrids,
            self.zooms,
            config.grid.latent_level - levels[0],
            r.latent_channels,
            r.n_blocks,
            BlockConfigs.of(config.blocks, r, n_forcings=len(self.reconstructor_forcings)),
            r.inner_channels,
        )
        self.forecaster = Forecaster(
            self.reconstructor.ae.grid_layers,
            self.reconstructor.latent_features,
            f.n_context,
            f.n_blocks,
            BlockConfigs.of(config.blocks, f, n_forcings=len(forcings.names)),
            f.token_len_time,
            memory,
        )
        self.forecast_zoom = max(self.reconstructor.latent_features)
        self.frozen = AveragedModel(self.reconstructor, multi_avg_fn=get_ema_multi_avg_fn(r.ema_decay))
        self.frozen.requires_grad_(False)

    def emb(self, times, forcings: Forcings) -> dict:
        """FieldSpaceNN's embedding input: one row of valid times (unix seconds) per window, and
        the forcings. A new dict every call, because FieldSpaceNN blocks add keys to it."""
        days = torch.tensor([[s / 86400.0 for s in row] for row in times])
        emb = {"TimeEmbedder": dict.fromkeys(self.all_zooms, days)}
        if forcings:
            emb["CellForcingEmbedder"] = forcings
        return emb

    def reconstructor_emb(self, seconds: float, forcings: Forcings) -> dict:
        """The reconstructor's own forcing columns and the time of the field, or a constant
        time without ``time_input``: a clock made its r8 fail at some hours (job 28418236)."""
        columns = self.reconstructor_forcings
        own = {z: f[..., columns] for z, f in forcings.items()} if columns else {}
        return self.emb([[seconds if self.reconstructor_time else 0.0]], own)

    def encode_frozen(self, levels: Levels, seconds: float, forcings: Forcings) -> Levels:
        return self.frozen.module.encode(levels, self.reconstructor_emb(seconds, forcings))

    def decode_frozen(self, latent: Levels, seconds: float, forcings: Forcings) -> Levels:
        return self.frozen.module.decode(latent, self.reconstructor_emb(seconds, forcings))

    def forecast(self, context: Levels, forcings: Forcings, times) -> Levels:
        """``forcings`` and ``times`` cover the context steps, then the forecast."""
        return self.forecaster(context, self.emb(times, forcings), times)

    def forward(self, levels: Levels, seconds: float, forcings: Forcings, batch: Window):
        """The reconstruction of x_t and the forecasts of ``batch``: one call, so that DDP sees
        every trainable parameter once."""
        latent = self.reconstructor.encode(levels, self.reconstructor_emb(seconds, forcings))
        recon = self.reconstructor.decode(latent, self.reconstructor_emb(seconds, forcings))
        return recon, self.forecast(batch.context, batch.forcings, batch.seconds)


def linear_warmup(n_updates: int):
    """`LambdaLR` factor of a linear ramp over ``n_updates`` updates: (n + 1) / n_updates at update n, then 1."""
    return (lambda n: min(1.0, (n + 1) / n_updates)) if n_updates else (lambda n: 1.0)


class OnlineReconstructorForecaster:
    """:class:`ReconstructorForecaster` trained by one :meth:`train_step` per sample step of
    ``sample_seconds``. ``n_owned``: the patch's own tokens (default: all), before its ghosts.
    The replay stores and draws whole chunks of n_context + 1 sample steps (`ReplayBuffer`). Each
    param group's learning rate ramps up linearly: the reconstructor's and the forecaster's from
    the first update, the memory gate's from the first update that reads the memory. So does the
    span the memory is read over, from ``memory_initial_seconds`` to ``memory_seconds``; the ring
    always holds the whole ``memory_seconds``."""

    def __init__(self, mgrids, config: Config, sample_seconds: float, device: torch.device, n_owned: int | None = None):
        r, f = config.reconstructor, config.forecaster

        def steps(seconds: float) -> int:
            return int(seconds // sample_seconds)

        self.device, self.grad_clip, self.sample_seconds = device, config.training.grad_clip, sample_seconds
        self.n_owned = len(mgrids[0]["coords"]) if n_owned is None else n_owned
        memory = None
        if steps(f.memory_seconds):  # the whole span before the live window's context
            size = f.n_context + steps(f.memory_seconds)
            memory = {
                "size": size, "span": f.memory_initial_seconds, "topk": f.memory_topk, "skip": steps(f.memory_skip_seconds)
            }
        # FieldSpaceNN makes device-less tensors in GridLayer and in forward passes.
        mgrids = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in grid.items()} for grid in mgrids]
        with torch.device(device):
            self.model = ReconstructorForecaster(mgrids, config, memory)
        distributed = dist.is_initialized() and dist.get_world_size() > 1
        self.ddp_model = DDP(self.model, broadcast_buffers=False) if distributed else self.model  # patches differ

        forecaster = self.model.forecaster
        memory_params = ["memory_gate", "memory_log_scale"] if forecaster.memory is not None else []
        groups = [
            {"params": self.model.reconstructor.parameters(), "lr": r.lr},
            {"params": [p for name, p in forecaster.named_parameters() if name not in memory_params], "lr": f.lr},
        ]
        ramps = [linear_warmup(steps(r.lr_warmup_seconds)), linear_warmup(steps(f.lr_warmup_seconds))]
        self.n_memory_updates = 0  # updates whose live window read the memory
        if memory_params:  # at the forecaster's rate a gate would move only ~lr per update
            groups.append({"params": [getattr(forecaster, name) for name in memory_params], "lr": f.memory_gate_lr})
            gate_ramp = linear_warmup(steps(f.memory_gate_lr_warmup_seconds))
            ramps.append(lambda n: gate_ramp(self.n_memory_updates))
            span_ramp = linear_warmup(steps(f.memory_span_warmup_seconds))
            initial, full = f.memory_initial_seconds, f.memory_seconds
            # span_ramp(n - 1) is n / n_updates: the first update that reads the memory reads the initial span
            self._memory_span = lambda: initial + (full - initial) * span_ramp(self.n_memory_updates - 1)
        self.optimizer = torch.optim.Adam(groups)
        self.scheduler = LambdaLR(self.optimizer, ramps)
        self.level_loss = MGMultiLoss({str(z): {"MSE_loss": 1.0} for z in self.model.zooms})
        generator = torch.Generator().manual_seed(dist.get_rank() if dist.is_initialized() else 0)
        self.replay_buffer = ReplayBuffer(
            f.n_context,
            steps(f.replay_seconds),
            f.replay_batch,
            generator,
            skip=steps(f.replay_skip_seconds),
            final_span=steps(f.replay_span_seconds),
            span_start=steps(f.replay_span_start_seconds),
            span_ramp=steps(f.replay_span_warmup_seconds),
        )

    def state_dict(self) -> dict:
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "n_memory_updates": self.n_memory_updates,
        }

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.n_memory_updates = state["n_memory_updates"]

    def stream_state_dict(self) -> dict:
        """This rank's own part of the state, which follows its patch's data: the replay buffer
        and the key/value memory (None without one)."""
        memory = self.model.forecaster.memory
        return {"replay": self.replay_buffer.state_dict(), "memory": memory and memory.state_dict()}

    def load_stream_state_dict(self, state: dict) -> None:
        self.replay_buffer.load_state_dict(state["replay"], self.device)
        if self.model.forecaster.memory is not None:
            self.model.forecaster.memory.load_state_dict(state["memory"], self.device)

    def _owned(self, levels: Levels) -> Levels:
        return {z: t[:, :, :, : self.n_owned * 4**z] for z, t in levels.items()}

    def _loss(self, output: Levels, target: Levels):
        """The sum of the per-level MSEs on the owned cells, and each of them for the log."""
        total, parts = self.level_loss(self._owned(output), self._owned(target))
        return total, {z: float(parts[f"group0_level{z}_var0_MSE_loss"]) for z in target}

    def _mean_square(self, levels: Levels) -> dict[int, float]:
        return {z: float(t.square().mean()) for z, t in self._owned(levels).items()}

    def _forecaster_forcings(self, forcings: Forcings) -> Forcings:
        return {z: f for z, f in forcings.items() if z == self.model.forecast_zoom}

    def train_step(self, levels: Levels, forcings: Forcings, seconds: float) -> dict:
        """One update on the normalized field and forcings valid at ``seconds`` once the context
        is full, then their frozen latent joins the context. The per-level losses and their
        references (``state_ms``: loss of predicting zero, ``latent_persist``: of persistence);
        empty while the context fills."""
        stats = {}
        self.model.train()
        with torch.device(self.device):
            with torch.no_grad():
                latent = self.model.encode_frozen(levels, seconds, forcings)
            if self.replay_buffer.context_full:
                stats = self._update(levels, forcings, latent, seconds)
            self.replay_buffer.append(seconds, latent, self._forecaster_forcings(forcings))
        return stats

    def _update(self, levels: Levels, forcings: Forcings, latent: Levels, seconds: float) -> dict:
        context, context_forcings, context_seconds = self.replay_buffer.context()
        live = Window(context, latent, append_slot(context_forcings, forcings), [*context_seconds, seconds])
        batch = stack_windows([live, *self.replay_buffer.sample()])
        forecaster = self.model.forecaster
        if forecaster.memory is not None:  # kept for the forecast of this sample step
            forecaster.memory.span = self._memory_span()

        recon, forecast = self.ddp_model(levels, seconds, forcings, batch)
        loss_recon, recon_parts = self._loss(recon, levels)
        loss_latent, latent_parts = self._loss(forecast, batch.target)
        self.optimizer.zero_grad(set_to_none=True)
        (loss_recon + loss_latent).backward()
        norms = [nn.utils.clip_grad_norm_(group["params"], self.grad_clip) for group in self.optimizer.param_groups]
        if all(torch.isfinite(norm) for norm in norms):  # gradients are averaged, so every rank agrees
            self.optimizer.step()
            self.model.frozen.update_parameters(self.model.reconstructor)
        if forecaster.memory_age is not None:  # the live window read the memory
            self.n_memory_updates += 1
        self.scheduler.step()

        persistence = {z: batch.target[z] - batch.context[z][:, :, -1:] for z in batch.target}
        stats = {
            "recon": recon_parts,
            "state_ms": self._mean_square(levels),
            "latent_mse": latent_parts,
            "latent_persist": self._mean_square(persistence),
        }
        if self.replay_buffer.size:
            buffer = self.replay_buffer
            stats["replay"] = {"span_d": buffer.span() * self.sample_seconds / 86400, "chunks": len(buffer.chunks)}
        if forecaster.memory is not None:
            forecaster.remember(context_seconds[-1])
            age = forecaster.memory_age
            stats["memory"] = {
                "gate": float(torch.sigmoid(forecaster.memory_gate).mean()),
                "scale": float(forecaster.memory_log_scale.exp().mean()),
                "age_h": 0.0 if age is None else float(age[:, : self.n_owned].mean()),
                "span_h": forecaster.memory.span / 3600.0,
            }
        return stats

    @torch.no_grad()
    def predict_increment(self, seconds: float, forcings: Forcings) -> Levels | None:
        """D̄(ĉ) - D̄(c̄_latest), the normalized change from the latest state to ``seconds``;
        None while the context fills. ``forcings``: those at ``seconds`` as far as known. Both
        decodes use them and the time of c̄_latest, so anything the decoder does with either
        cancels (job 28418236)."""
        if not self.replay_buffer.context_full:
            return None
        self.model.eval()
        context, context_forcings, context_seconds = self.replay_buffer.context()
        last_seconds, last_latent, _ = self.replay_buffer.latest
        with torch.device(self.device):
            forecast = self.model.forecast(context, append_slot(context_forcings, forcings), [[*context_seconds, seconds]])
            forecast = self.model.decode_frozen(forecast, last_seconds, forcings)
            last = self.model.decode_frozen(last_latent, last_seconds, forcings)
            return {z: forecast[z] - last[z] for z in forecast}
