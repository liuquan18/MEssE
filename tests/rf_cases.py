"""A small reconstructor-forecaster setup for the model and trainer tests (CPU, no comin, no MPI).

The structure of the year configuration on the icosahedral test globe: levels 0, 2, 3, 4 (backbone 0;
level 1 has a grid layer but no data) and latent level 2, so two compression stages. The patch is two
owned backbone cells, one with all 12 neighbours and one of those, then the cells that touch them (ghosts).
"""

import functools
from dataclasses import replace

import numpy as np
import torch
from icosahedron import icosahedral_mgrid

from messe.common_utils.nested_grid import ghost_cells, patch_mgrid
from messe.reconstructor_forecaster.config import (
    BlocksConfig,
    Config,
    ForcingsConfig,
    ForecasterConfig,
    GridConfig,
    MemoryConfig,
    ReconstructorConfig,
    ReplayConfig,
    RunConfig,
    TrainingConfig,
)
from messe.reconstructor_forecaster.icon_tokenizer import join_levels, level_means, split_levels
from messe.reconstructor_forecaster.trainer import OnlineReconstructorForecaster

LEVELS, LATENT_LEVEL, N_CONTEXT, NLEV = [0, 2, 3, 4], 2, 3, 1
ZOOMS = LEVELS
T0, DT = 1.78e9, 600.0
N_OWNED = 2
CPU = torch.device("cpu")

SMALL = Config(
    run=RunConfig(icon_var="uas", sample_seconds=DT, dry_run_seconds=0.0, save_interval_seconds=DT, log_seconds=DT),
    grid=GridConfig(dir="", levels=LEVELS, latent_level=LATENT_LEVEL),
    forcings=ForcingsConfig(icon_fields=["sst"]),
    blocks=BlocksConfig(att_dim=16, n_head_channels=4, hidden_dim=16, embed_dim=8),
    training=TrainingConfig(grad_clip=1.0),
    reconstructor=ReconstructorConfig(
        n_blocks=1, latent_channels=4, inner_channels=4, ema_decay=0.99, lr=2e-4, lr_warmup_seconds=0.0
    ),
    forecaster=ForecasterConfig(n_blocks=1, n_context=N_CONTEXT, lr=2e-4, lr_warmup_seconds=0.0),
    replay=ReplayConfig(
        seconds=0.0, skip_seconds=0.0, batch=10, span_seconds=0.0, span_start_seconds=0.0, span_warmup_seconds=0.0
    ),
    memory=MemoryConfig(
        seconds=20 * DT, skip_seconds=0.0, topk=4, gate_lr=1e-2, gate_lr_warmup_seconds=0.0, initial_seconds=20 * DT,
        span_warmup_seconds=0.0,
    ),
)
N_FORCINGS = len(SMALL.forcings.names)
INSOLATION = SMALL.forcings.names.index("insolation")
FIRST_READ = 2 * N_CONTEXT  # the first sample step whose window sees a memory entry (that of step N_CONTEXT)


def small_config(**sections) -> Config:
    """SMALL with the keys of ``sections`` changed, e.g. ``forecaster={"lr": 0.0}``. A replay without a span of
    its own keeps its size as the span."""
    if "seconds" in sections.get("replay", {}):
        sections["replay"] = {"span_seconds": sections["replay"]["seconds"], **sections["replay"]}
    return replace(SMALL, **{name: replace(getattr(SMALL, name), **keys) for name, keys in sections.items()})


@functools.cache
def globe():
    return icosahedral_mgrid(n_zooms=5, n_levels=5)


@functools.cache
def patch_backbone() -> torch.Tensor:
    touching = globe()[0]["adjc"].numpy()
    centre = int(np.flatnonzero(~globe()[0]["adjc_mask"].any(1).numpy())[0])  # a cell with all 12 neighbours
    owned = np.array([centre, touching[centre, 1]])
    return torch.from_numpy(np.concatenate([owned, ghost_cells(owned, touching)]))


def n_fine() -> int:
    return len(patch_backbone()) * 4 ** ZOOMS[-1]


def make_trainer(n_owned=N_OWNED, backbone=None, **sections) -> OnlineReconstructorForecaster:
    """A trainer of ``small_config(**sections)`` on the test patch (or on ``backbone``)."""
    backbone = patch_backbone() if backbone is None else backbone
    torch.manual_seed(0)
    return OnlineReconstructorForecaster(patch_mgrid(globe(), backbone), small_config(**sections), DT, CPU, n_owned)


def random_values(seed: int, width: int) -> torch.Tensor:
    return torch.randn(n_fine(), width, generator=torch.Generator().manual_seed(seed))


def levels(k):
    """The normalized field of sample step k, as levels."""
    return split_levels(random_values(100 + k, NLEV), ZOOMS)


def forcings(k):
    """The normalized forcings of sample step k, as levels."""
    return level_means(random_values(200 + k, N_FORCINGS), ZOOMS)


def train(trainer, start, stop) -> dict:
    """Sample steps ``start`` .. ``stop`` - 1; the stats of the last one."""
    for k in range(start, stop):
        stats = trainer.train_step(levels(k), forcings(k), T0 + k * DT)
    return stats


def predict(trainer, k):
    """The increment to sample step k as an (n_fine, nlev) field, with the forcings of step k; None while the
    context fills."""
    increment = trainer.predict_increment(T0 + k * DT, forcings(k))
    return None if increment is None else join_levels(increment, ZOOMS)
