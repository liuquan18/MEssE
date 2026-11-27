"""ComIn plugin: training RECONSTRUCTOR + FORECASTER (RF) in real time while ICON
is running.

ICON in R2B8 is running on 32 GPUs, and the AI model is trained on the same
devices with DDP. The data on each GPU at each time step is accessed through
ComIn.

ICON is firstly dry run for ``run.dry_run_seconds`` of model time, collecting
the per-cell mean/std for normalization. After that, every ``run.sample_seconds``
of model time, the RF is trained.

The forcing fields are ``forcings.icon_fields`` (SST, sea ice), ``forcings.insolation``
(TOA incoming shortwave flux) and ``forcings.statics``: the orography (ICON's
surface height, from ComIn's half-level heights), the cell position (cell centre
as a unit vector on the sphere) and the orientation (which way the backbone cell
points, up or down).
"""

import os
import shutil
import time

import comin
import torch
import torch.distributed as dist
from fieldspacenn.src.data.normalizer import MeanStdNormalizer
from mpi4py import MPI

from messe.common_utils.icon_data import (
    extract_icon_cells,
    insert_icon_cells,
    parse_icon_datetime,
    sample_interval,
    setup_mpi_dist,
)
from messe.common_utils.nested_grid import build_ml_grid
from messe.common_utils.training import RunningMeanStd, mean_stats, save_checkpoint
from messe.reconstructor_forecaster.config import load_config
from messe.reconstructor_forecaster.forcings import static_forcings, toa_insolation
from messe.reconstructor_forecaster.icon_tokenizer import IconTokenizer
from messe.reconstructor_forecaster.model import OnlineReconstructorForecaster

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
CONFIG_PATH = os.environ["MESSE_RF_CONFIG"]
CONFIG = load_config(CONFIG_PATH)
DOMAIN_ID = 1
LEVELS = CONFIG.grid.levels
FORCING_NAMES = CONFIG.forcings.names
CHECKPOINT_PATH = os.path.join(os.getcwd(), "saved_models", "fieldspace_rf_online.pt")
os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
DEVICE = torch.device("cuda", 0)

# ----------------------------------------------------------------------------
# Ranks, grids, patches
# ----------------------------------------------------------------------------
comm = MPI.Comm.f2py(comin.parallel_get_host_mpi_comm())
compute_comm, rank, n_ranks, has_gpu = setup_mpi_dist(comm)
comin.print_info(f"config {CONFIG_PATH}: {CONFIG}")
if rank == 0:
    shutil.copy(CONFIG_PATH, os.path.join(os.getcwd(), "rf_config_used.yaml"))
assert comm.allreduce(int(has_gpu)) == comm.Get_size(), "every ICON work rank needs its own GPU"

domain = comin.descrdata_get_domain(DOMAIN_ID)
TOKENIZER = IconTokenizer.build(
    compute_comm,
    domain.cells,
    build_ml_grid(CONFIG.grid.dir, LEVELS[0], LEVELS[-1]),
    LEVELS,
    CONFIG.grid.ghost_rings,
    DEVICE,
)
for _line in TOKENIZER.summary():
    comin.print_info(_line)
CELL_LON, CELL_LAT = TOKENIZER.mgrids[-1]["coords"].to(DEVICE).T  # radian
STATIC_FORCING = static_forcings(CONFIG.forcings.statics, TOKENIZER, domain.cells, DEVICE)


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
class State:
    icon_var = None
    predict_var = None
    forcing_vars = []
    first_seconds = None
    sample_seconds = None  # whole ICON steps
    normalizer: RunningMeanStd = None  # per cell, of the forecast variable
    forcing_norm: MeanStdNormalizer = None  # one global mean/std per forcing
    trainer: OnlineReconstructorForecaster = None
    step = 0  # sample steps since the dry run
    forecast = None  # valid at the next sample step
    log_rows = []


def _seconds() -> float:
    return parse_icon_datetime(comin.current_get_datetime()).timestamp()


def _patch(variables) -> torch.Tensor:
    """Collective: (n_patch, levels of all variables) of this rank's patch, straight from ICON's GPU memory."""
    n = domain.cells.ncells
    columns = [torch.as_tensor(extract_icon_cells(var, n), device=DEVICE).reshape(n, -1).float() for var in variables]
    return TOKENIZER.gather(torch.cat([torch.empty(n, 0, device=DEVICE), *columns], dim=1))


def _global_mean_std(patch: torch.Tensor):
    """Collective: mean and std of every column over every ICON cell once."""
    values = patch[: TOKENIZER.n_owned_cells].double()
    sums = torch.stack([values.sum(dim=0), values.square().sum(dim=0)])
    torch.cuda.synchronize()  # MPI does not wait for the CUDA stream that wrote sums
    compute_comm.Allreduce(MPI.IN_PLACE, sums)
    mean, mean_square = sums / compute_comm.allreduce(len(values))
    return mean.float(), (mean_square - mean**2).clamp(min=1e-12).sqrt().float()


def _forcing(seconds: float, icon_forcing: torch.Tensor) -> torch.Tensor:
    """(n_patch, len(FORCING_NAMES)) physical forcings at ``seconds``. ICON's
    fields are only known now: ``icon_forcing`` serves later times too."""
    columns = [icon_forcing]
    if CONFIG.forcings.insolation:
        columns.append(toa_insolation(seconds, CELL_LON, CELL_LAT)[:, None])
    return torch.cat(columns + [STATIC_FORCING], dim=1)


def _trainer(seconds: float, icon_forcing: torch.Tensor) -> OnlineReconstructorForecaster:
    """Collective: the forcings' global mean/std at ``seconds``, then the
    trainer, from the checkpoint if there is one."""
    std = State.normalizer.stats.std
    comin.print_info(
        f"dry run done at {comin.current_get_datetime()}: per-cell mean/std of {CONFIG.run.icon_var} from "
        f"{State.normalizer.count} samples (rank 0 std {float(std.min()):.3g}-{float(std.max()):.3g}); "
        f"training starts once {CONFIG.forecaster.n_context} sample steps of context are cached"
    )
    mean, std = _global_mean_std(_forcing(seconds, icon_forcing))
    comin.print_info("forcings (mean±std over all cells): " + " ".join(
        f"{name}={m:.4g}±{s:.4g}" for name, m, s in zip(FORCING_NAMES, mean.tolist(), std.tolist())))
    flat = [name for name, m, s in zip(FORCING_NAMES, mean.tolist(), std.tolist()) if s <= 1e-6 * (1 + abs(m))]
    if flat:
        raise RuntimeError(f"forcings without spread over the globe, read wrongly? {flat}")
    State.forcing_norm = MeanStdNormalizer({"mean": mean, "std": std}, {})

    trainer = OnlineReconstructorForecaster(
        TOKENIZER.mgrids,
        LEVELS,
        CONFIG.grid.latent_level,
        n_owned=TOKENIZER.n_owned_tokens,
        device=DEVICE,
        **CONFIG.trainer_kwargs(State.sample_seconds),
    )
    if os.path.exists(CHECKPOINT_PATH):
        ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
        trainer.model.load_state_dict(ckpt["model_state_dict"])
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        State.step = trainer.n_updates = ckpt["step"]
        comin.print_info(f"restored {CHECKPOINT_PATH} at step {State.step}")
    n_recon = sum(p.numel() for p in trainer.model.reconstructor.parameters())
    n_forecast = sum(p.numel() for p in trainer.model.forecaster.parameters())
    comin.print_info(f"reconstructor {n_recon:,} / forecaster {n_forecast:,} parameters")
    return trainer


def _start_sampling(now: float) -> None:
    """The first callback: the sample interval in whole ICON steps, and what
    the config's model times mean in sample steps."""
    State.first_seconds = now
    stride, State.sample_seconds = sample_interval(CONFIG.run.sample_seconds, comin.descrdata_get_timesteplength(DOMAIN_ID))
    comin.print_info(f"sampling every {stride} ICON steps = {State.sample_seconds} s")
    n_dry = int(CONFIG.run.dry_run_seconds // State.sample_seconds)
    comin.print_info(f"dry run: {n_dry} sample steps = {n_dry * stride} ICON steps = {n_dry * State.sample_seconds:.0f} s")
    n_replay = int(CONFIG.forecaster.replay_seconds // State.sample_seconds)
    comin.print_info(
        f"latent replay: keeps the last {n_replay} windows = {n_replay * State.sample_seconds:.0f} s "
        f"({n_replay + CONFIG.forecaster.n_context} latents, each stored once), "
        f"draws {CONFIG.forecaster.replay_batch} per update; windows from the first "
        f"{CONFIG.forecaster.replay_warmup_seconds:.0f} s after the dry run are never replayed"
    )
    kwargs = CONFIG.trainer_kwargs(State.sample_seconds)
    comin.print_info(
        f"key/value memory (last forecaster block): keeps {kwargs['memory_size']} sample steps; a window reads "
        f"the top {kwargs['memory_topk']} entries of each cell's 13-cell window from the "
        f"{CONFIG.forecaster.memory_seconds:.0f} s before its context, through a gate with learning rate "
        f"{kwargs['lr_memory_gate']:g}; the first {kwargs['memory_warmup']} updates are not stored"
        if kwargs["memory_size"]
        else "key/value memory: off"
    )


def _score_and_write(patch: torch.Tensor):
    """Collective: the RMSE of the forecast made one sample step ago against
    ``patch``, then that forecast into ``var_predict``; None without a forecast."""
    if State.forecast is None:
        return None
    error = State.forecast - patch
    insert_icon_cells(TOKENIZER.scatter(State.forecast).double(), State.predict_var, indices=TOKENIZER.owned_rows)
    return float(error[: TOKENIZER.n_owned_cells].square().mean().sqrt())


def _train_and_forecast(patch: torch.Tensor, icon_forcing: torch.Tensor, now: float):
    """One update on ``patch`` at ``now``, then the forecast for the next
    sample step. Returns the update's losses (empty while the context fills)
    and its wall time."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    then = now + State.sample_seconds
    levels = TOKENIZER.split(State.normalizer.normalize(patch))
    stats = State.trainer.train_step(levels, _forcing_levels(now, icon_forcing), now)
    increment = State.trainer.predict_increment(then, _forcing_levels(then, icon_forcing))
    torch.cuda.synchronize()
    State.forecast = None if increment is None else patch + TOKENIZER.join(increment) * State.normalizer.stats.std
    return stats, time.perf_counter() - start


def _forcing_levels(seconds: float, icon_forcing: torch.Tensor):
    return TOKENIZER.means(State.forcing_norm.normalize(_forcing(seconds, icon_forcing)))


def _level_name(zoom: int) -> str:
    return f"{'R2B' if zoom == 0 else 'r'}{LEVELS[0] + zoom}"


def _per_level(values: dict) -> str:
    return " ".join(f"{_level_name(z)}={v:.4g}" for z, v in values.items())


def _log(row: dict) -> None:
    """Collects ``row``; every ``run.log_seconds`` logs the means of the rows."""
    State.log_rows.append(row)
    if len(State.log_rows) < max(1, int(CONFIG.run.log_seconds // State.sample_seconds)):
        return
    means = mean_stats(State.log_rows)
    State.log_rows.clear()
    losses = " ".join(f"{key}[{_per_level(means[key])}]" for key in ("recon", "state_ms", "latent_mse", "latent_persist"))
    if "memory" in means:
        losses += " memory[" + " ".join(f"{key}={value:.4g}" for key, value in means["memory"].items()) + "]"
    comin.print_info(
        f"step={State.step} fc_rmse={means['fc_rmse']:.4f} {losses} "
        f"train_s={means['train_s']:.2f} torch_peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.1f}"
    )


def _save_checkpoint() -> None:
    norm = State.normalizer.stats
    extra = {"norm_mean": norm.mean, "norm_std": norm.std}
    extra.update(forcings=FORCING_NAMES, forcing_mean=State.forcing_norm.mean, forcing_std=State.forcing_norm.std)
    save_checkpoint(State.trainer, CHECKPOINT_PATH, rank, State.step, extra)
    comin.print_info(f"checkpoint at step {State.step}, {comin.current_get_datetime()}: {CHECKPOINT_PATH}")


# ----------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------
comin.var_request_add(("var_predict", DOMAIN_ID), lmodexclusive=True)
comin.request_metadata(("var_predict", DOMAIN_ID)).update(zaxis_id=comin.COMIN_ZAXIS_2D)


@comin.EP_SECONDARY_CONSTRUCTOR
def sec_ctor():
    ep = [comin.EP_ATM_WRITE_OUTPUT_BEFORE]
    State.icon_var = comin.var_get(ep, (CONFIG.run.icon_var, DOMAIN_ID), comin.COMIN_FLAG_READ | comin.COMIN_FLAG_DEVICE)
    State.predict_var = comin.var_get(ep, ("var_predict", DOMAIN_ID), comin.COMIN_FLAG_WRITE | comin.COMIN_FLAG_DEVICE)
    State.forcing_vars = [comin.var_get(ep, (name, DOMAIN_ID), comin.COMIN_FLAG_READ | comin.COMIN_FLAG_DEVICE) for name in CONFIG.forcings.icon_fields]


@comin.EP_ATM_WRITE_OUTPUT_BEFORE
def sample_step():
    """Once per sample interval of model time. All ranks see the same ICON
    time, so they take the same branches, as the collectives and DDP need."""
    now = _seconds()
    if State.first_seconds is None:
        _start_sampling(now)
    if round(now - State.first_seconds) % State.sample_seconds:
        return
    patch = _patch([State.icon_var])
    if State.normalizer is None:
        State.normalizer = RunningMeanStd(patch.shape, int(CONFIG.run.dry_run_seconds // State.sample_seconds), DEVICE)
    if not State.normalizer.update(patch):
        return

    icon_forcing = _patch(State.forcing_vars)
    if State.trainer is None:
        State.trainer = _trainer(now, icon_forcing)
    fc_rmse = _score_and_write(patch)
    stats, train_s = _train_and_forecast(patch, icon_forcing, now)
    if stats:
        _log({**stats, "fc_rmse": fc_rmse, "train_s": train_s})
    State.step += 1
    if State.step % max(1, int(CONFIG.run.save_interval_seconds // State.sample_seconds)) == 0:
        _save_checkpoint()


@comin.EP_DESTRUCTOR
def destructor():
    if dist.is_initialized():
        dist.destroy_process_group()
