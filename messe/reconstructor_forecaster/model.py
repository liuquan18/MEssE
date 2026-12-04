"""RECONSTRUCTOR + FORECASTER on one rank's patch (`.claude/schematic.pdf`); trainer.py trains them.

x is the field, c = E(x) its latent, ĉ a forecast, D the decoder; a bar (c̄ = Ē(x)) marks the frozen copy,
an exponential moving average of the reconstructor; h are the forcings. Fields and forcings come as levels
(`IconTokenizer`): zoom z = R2B level - backbone level.

RECONSTRUCTOR  x_t -> E(.|h_t) -> c_t -> D(.|h_t), FieldSpaceNN's `MG_AutoEncoder`: each residual level
    finer than the latent level is folded into the next coarser one.
FORECASTER     c̄_{t-H} .. c̄_{t-1} -> ĉ_t, FieldSpaceNN attention blocks on the latent levels. The last one
    also reads a key/value memory of earlier live windows (`KVMemory`).

A token is one backbone cell with the ring of cells touching it, and it attends to itself and its 12
neighbours. The forcings are not compressed: every block embeds each cell's forcings at its finest zoom and
modulates its tokens with them (AdaLN), so the latent codes only what they do not explain.
"""

import itertools
from dataclasses import dataclass

import torch
import torch.nn as nn
from fieldspacenn.src.models.mg_autoencoder.mg_autoencoder import MG_AutoEncoder
from fieldspacenn.src.models.mg_transformer.mg_base_model import create_encoder_decoder_block
from fieldspacenn.src.modules.embedding import embedder as fs_embedder
from fieldspacenn.src.modules.field_space.field_space_attention import FieldSpaceAttentionConfig
from fieldspacenn.src.modules.field_space.field_space_layer import FieldSpaceLayerConfig
from fieldspacenn.src.modules.grids.grid_layer import tokens_with_ring
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from messe.reconstructor_forecaster.config import BlocksConfig, Config, ForecasterConfig, MemoryConfig, ReconstructorConfig
from messe.reconstructor_forecaster.icon_tokenizer import ForcingLevels, Levels, sample_configs
from messe.reconstructor_forecaster.kv_memory import KVMemory
from messe.reconstructor_forecaster.latent_replay import Window

TIME_SCALES_DAYS = [1.0, 30.4375, 365.25]  # FieldSpaceNN's TimeEmbedder periods without the 7-day one


class CellForcingEmbedder(fs_embedder.StaticVariableEmbedder):
    """`StaticVariableEmbedder` without its neighbourhood, which assumes the whole globe.
    Input: the forcings at the block's zoom, (b, t, n_zoom, n_forcings)."""

    def __init__(self, name, in_channels, embed_dim, zoom, **kwargs):
        super().__init__(name, in_channels, embed_dim, zoom)

    def forward(self, forcings: ForcingLevels, **kwargs) -> torch.Tensor:
        return self.embedding_fn(forcings[self.zoom])


fs_embedder.CellForcingEmbedder = CellForcingEmbedder  # FieldSpaceNN finds embedders by name in its module


@dataclass(frozen=True)
class BlockConfigs:
    """FieldSpaceNN ``ext`` block configs of one model: local attention between tokens with token overlap,
    conditioned on the time and ``n_forcings`` forcings."""

    blocks: BlocksConfig
    n_forcings: int

    def embedding(self, zoom: int) -> dict:
        """The time embedding and the forcings' embedding at ``zoom``, summed."""
        confs = {
            "TimeEmbedder": {
                "in_channels": 1,
                "embed_dim": self.blocks.embed_dim,
                "time_scales": TIME_SCALES_DAYS,
                "time_min": 0.0,
                "time_max": 1.0,
                "use_linear": False,
                "shared": False,  # FieldSpaceNN's shared-embedder cache is process-wide
            },
            "CellForcingEmbedder": {"in_channels": self.n_forcings, "embed_dim": self.blocks.embed_dim, "shared": False},
        }
        return {"embed_names": list(confs), "embed_mode": "sum", "embed_confs": confs, "input_zoom": zoom}

    def attention(self, zooms, token_len_time: int = 1) -> FieldSpaceAttentionConfig:
        return FieldSpaceAttentionConfig(
            token_zoom=0,
            q_zooms=list(zooms),
            kv_zooms=list(zooms),
            att_dim=self.blocks.att_dim,
            n_head_channels=self.blocks.n_head_channels,
            token_len_time=token_len_time,
            token_overlap_space=True,
            seq_len_zoom=0,
            seq_overlap_space=True,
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
            hidden_dim=self.blocks.hidden_dim,
        )


def autoencoder_configs(
    zooms: list[int], latent_zoom: int, latent_channels: int, inner_channels: int, n_blocks: int, configs: BlockConfigs
):
    """Encoder and decoder block configs of the staged compression and the channels of every latent level.
    Stage by stage the finest residual level is folded into the next coarser one, down to ``latent_zoom``
    (``latent_channels``; the levels in between get ``inner_channels``), with ``n_blocks`` attention blocks
    around each stage."""
    stages = [(fine, parent) for parent, fine in itertools.pairwise(zooms[1:]) if fine > latent_zoom][::-1]
    zooms = list(zooms)
    encoder = {f"att_in_{i}": configs.attention(zooms) for i in range(n_blocks)}
    for s, (fine, parent) in enumerate(stages):
        zooms.remove(fine)
        target = latent_channels if s == len(stages) - 1 else inner_channels
        encoder[f"compress_{s}"] = configs.field_layer([parent, fine], [parent], parent, list(zooms), target)
        encoder.update({f"att_{s}_{i}": configs.attention(zooms) for i in range(n_blocks)})
    latent_features = {z: latent_channels if z in dict(stages).values() else 1 for z in zooms}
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
    def __init__(self, mgrids, zooms: list[int], latent_zoom: int, config: ReconstructorConfig, configs: BlockConfigs):
        super().__init__()
        encoder, decoder, self.latent_features = autoencoder_configs(
            zooms, latent_zoom, config.latent_channels, config.inner_channels, config.n_blocks, configs
        )
        self.ae = MG_AutoEncoder(
            mgrids=mgrids,
            in_zooms=zooms,
            encoder_block_configs=encoder,
            decoder_block_configs=decoder,
            n_head_channels=configs.blocks.n_head_channels,
        )
        self.sample_configs = sample_configs(1, 0, range(len(mgrids)))

    # FieldSpaceNN blocks write their outputs into the input dict, so they get copies.
    def encode(self, levels: Levels, emb) -> Levels:
        return self.ae.ae_encode([dict(levels)], sample_configs=self.sample_configs, emb_groups=[emb])[0]

    def decode(self, latent: Levels, emb) -> Levels:
        return self.ae.ae_decode([dict(latent)], sample_configs=self.sample_configs, emb_groups=[emb])[0]


class Forecaster(nn.Module):
    """Attention blocks over the ``n_context`` context latents plus a future slot (a copy of the newest),
    whose output is the forecast. A token holds all slots of its cells. The gates start near zero, so the
    untrained forecast is persistence."""

    def __init__(
        self,
        grid_layers,
        latent_features: dict[int, int],
        config: ForecasterConfig,
        configs: BlockConfigs,
        memory: MemoryConfig,
        sample_seconds: float,
    ):
        super().__init__()
        zooms = sorted(latent_features)
        self.blocks = nn.ModuleList(
            create_encoder_decoder_block(
                configs.attention(zooms, token_len_time=config.n_context + 1),
                zooms,
                [latent_features[z] for z in zooms],
                [1],
                grid_layers=grid_layers,
                n_head_channels=configs.blocks.n_head_channels,
            )
            for _ in range(config.n_blocks)
        )
        self.sample_configs = sample_configs(config.n_context, 1, range(len(grid_layers)))
        layer = self.blocks[-1].blocks[0].grid_layer_att
        window = tokens_with_ring(layer.adjc, layer.adjc_mask, 1)  # FieldSpaceNN's local attention windows
        self.memory = KVMemory.of(
            memory, config.n_context, sample_seconds, window, configs.blocks.heads, configs.blocks.n_head_channels
        )

    def forward(self, context: Levels, emb, times) -> Levels:
        """``times``: valid times of the context steps then the forecast, one row per window."""
        x = [{z: torch.cat([c, c[:, :, -1:]], dim=2) for z, c in context.items()}]
        for block in self.blocks[:-1]:
            x = block(x, sample_configs=self.sample_configs, emb_groups=[emb])
        x = self._last_block(x[0], emb, times)
        return {z: t[:, :, -1:] for z, t in x.items()}

    def _last_block(self, x: Levels, emb, times) -> Levels:
        """`FieldSpaceAttentionModule.forward` for its one group, with the memory in the attention."""
        module = self.blocks[-1]
        block = module.blocks[0]
        x_base, q, k, v, _, shape = block.create_QKV(x, emb=emb, sample_configs=self.sample_configs)
        out = self.memory(q, k, v, times)
        x_zooms = block.forward_mlp(x, x_base, out, shape, emb=emb, sample_configs=self.sample_configs)
        return {z: x_zooms[z] for z in module.out_zooms}


class ReconstructorForecaster(nn.Module):
    """Both models and the frozen (EMA) copy of the reconstructor. The forecaster gets every forcing on its
    finest latent zoom and the model times. The reconstructor gets every forcing but the insolation, and a
    constant time: a clock made its r8 fail at some hours (job 28418236)."""

    def __init__(self, mgrids, config: Config, sample_seconds: float):
        super().__init__()
        levels = config.grid.levels
        self.zooms = [level - levels[0] for level in levels]
        self.all_zooms = list(range(len(mgrids)))
        self.reconstructor_columns = config.forcings.reconstructor_columns
        self.reconstructor = Reconstructor(
            mgrids,
            self.zooms,
            config.grid.latent_level - levels[0],
            config.reconstructor,
            BlockConfigs(config.blocks, len(self.reconstructor_columns)),
        )
        self.forecaster = Forecaster(
            self.reconstructor.ae.grid_layers,
            self.reconstructor.latent_features,
            config.forecaster,
            BlockConfigs(config.blocks, len(config.forcings.names)),
            config.memory,
            sample_seconds,
        )
        self.forecast_zoom = max(self.reconstructor.latent_features)
        self.frozen = AveragedModel(self.reconstructor, multi_avg_fn=get_ema_multi_avg_fn(config.reconstructor.ema_decay))
        self.frozen.requires_grad_(False)

    def emb(self, times, forcings: ForcingLevels) -> dict:
        """FieldSpaceNN's embedding input: one row of valid times (unix seconds) per window, and the
        forcings. A new dict every call, because FieldSpaceNN blocks add keys to it."""
        days = torch.tensor([[s / 86400.0 for s in row] for row in times])
        return {"TimeEmbedder": dict.fromkeys(self.all_zooms, days), "CellForcingEmbedder": forcings}

    def reconstructor_emb(self, forcings: ForcingLevels) -> dict:
        return self.emb([[0.0]], {z: f[..., self.reconstructor_columns] for z, f in forcings.items()})

    def forecaster_forcings(self, forcings: ForcingLevels) -> ForcingLevels:
        return {self.forecast_zoom: forcings[self.forecast_zoom]}

    def encode_frozen(self, levels: Levels, forcings: ForcingLevels) -> Levels:
        return self.frozen.module.encode(levels, self.reconstructor_emb(forcings))

    def decode_frozen(self, latent: Levels, forcings: ForcingLevels) -> Levels:
        return self.frozen.module.decode(latent, self.reconstructor_emb(forcings))

    def forecast(self, batch: Window) -> Levels:
        """ĉ of every window of ``batch``; the targets are not used."""
        return self.forecaster(batch.context, self.emb(batch.seconds, batch.forcings), batch.seconds)

    def forward(self, levels: Levels, forcings: ForcingLevels, batch: Window):
        """The reconstruction of x_t and the forecasts of ``batch``: one call, so that DDP sees every
        trainable parameter once."""
        latent = self.reconstructor.encode(levels, self.reconstructor_emb(forcings))
        recon = self.reconstructor.decode(latent, self.reconstructor_emb(forcings))
        return recon, self.forecast(batch)
