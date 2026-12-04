"""ComIn plugin: trains the reconstructor and the forecaster (trainer.py) while ICON runs, one DDP rank per
ICON work rank and GPU, with the settings of the YAML file named by MESSE_RF_CONFIG.

Every sample interval of model time: first a dry run for the per-cell mean/std of the field, then one
update and the forecast for the next sample step, which goes to ``var_predict`` then.

At every ICON checkpoint the state goes to MESSE_STATE_DIR, stamped with the model time (`StateFiles`): the
shared part (weights, optimizer, ...) and each rank's own part (normalizer, replay chunks, key/value memory,
forecast in flight). A run that ICON restarts goes on from the state of its restart time, as if never
stopped.
"""

import math
import os
import shutil
import time

import comin
import numpy as np
import torch
import torch.distributed as dist
from mpi4py import MPI

from messe.common_utils.icon_data import OwnedCells, parse_icon_datetime, sample_interval, start_ddp
from messe.common_utils.nested_grid import build_ml_grid
from messe.common_utils.training import RunningMeanStd, StateFiles, mean_stats, save_checkpoint
from messe.reconstructor_forecaster.config import load_config, sample_steps
from messe.reconstructor_forecaster.forcings import Forcings
from messe.reconstructor_forecaster.icon_tokenizer import IconTokenizer
from messe.reconstructor_forecaster.trainer import OnlineReconstructorForecaster

DOMAIN_ID = 1
DEVICE = torch.device("cuda", 0)
SEED = 42
STATE_DIR = os.path.abspath(os.environ["MESSE_STATE_DIR"])
CHECKPOINT = os.path.join(STATE_DIR, "fieldspace_rf_online.pt")  # latest weights, for offline use
READ = comin.COMIN_FLAG_READ | comin.COMIN_FLAG_DEVICE
WRITE = comin.COMIN_FLAG_WRITE | comin.COMIN_FLAG_DEVICE


def _model_seconds() -> float:
    return parse_icon_datetime(comin.current_get_datetime()).timestamp()


def _stamp(iso: str) -> str:
    return parse_icon_datetime(iso).strftime("%Y%m%dT%H%M%S")


def _synchronized_clock() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


class Plugin:
    def __init__(self, config_path: str):
        self.config = config = load_config(config_path)
        self.comm = MPI.Comm.f2py(comin.parallel_get_host_mpi_comm()).Dup()
        start_ddp(self.comm)
        comin.print_info(f"config {config_path}: {config}")
        if self.comm.Get_rank() == 0:
            shutil.copy(config_path, "rf_config_used.yaml")

        cells = comin.descrdata_get_domain(DOMAIN_ID).cells
        levels = config.grid.levels
        self.icon_cells = OwnedCells.of_domain(cells, DEVICE)
        self.ml_grids = build_ml_grid(config.grid.dir, levels[0], levels[-1])
        self.tokenizer = IconTokenizer.build(self.comm, self.icon_cells, self.ml_grids, levels)
        for line in self.tokenizer.summary():
            comin.print_info(line)
        surface_height = self.icon_cells.rows(np.asarray(cells.hhl)[:, -1:])
        self.forcings = Forcings(config.forcings, self.comm, self.tokenizer, surface_height)

        interval = comin.descrdata_get_simulation_interval()
        self.start = parse_icon_datetime(interval.exp_start).timestamp()
        stride, self.sample_seconds = sample_interval(config.run.sample_seconds, comin.descrdata_get_timesteplength(DOMAIN_ID))
        self.normalizer = RunningMeanStd(self._steps(config.run.dry_run_seconds))
        torch.manual_seed(SEED)
        self.trainer = OnlineReconstructorForecaster(
            self.tokenizer.mgrids, config, self.sample_seconds, DEVICE, self.tokenizer.n_owned_tokens
        )
        self.states = StateFiles(STATE_DIR, "rf", self.comm)
        self.forecast: torch.Tensor | None = None  # the field at the next sample step, once the context is full
        self.previous_field: torch.Tensor | None = None
        self.step = 0
        if _stamp(interval.run_start) != _stamp(interval.exp_start):
            self._restore(_stamp(interval.run_start))
        self.log_rows: list[dict] = []
        self._describe(stride)

        self.icon_var = self.predict_var = None
        self.forcing_vars = []
        comin.var_request_add(("var_predict", DOMAIN_ID), lmodexclusive=True)
        comin.request_metadata(("var_predict", DOMAIN_ID)).update(zaxis_id=comin.COMIN_ZAXIS_2D)

    def _steps(self, seconds: float) -> int:
        return sample_steps(seconds, self.sample_seconds)

    def _restore(self, stamp: str) -> None:
        """Everything as it was when ICON wrote the restart this run starts from."""
        shared, own = self.states.load(stamp, DEVICE)
        if not torch.equal(own["icon_ids"].cpu(), torch.from_numpy(self.tokenizer.icon_ids)):
            raise RuntimeError(f"{self.states.own_path(stamp)} is of another patch: ICON's decomposition or the rank count changed")
        self.trainer.load_state_dict(shared)
        self.forcings.load_state_dict(shared)
        self.trainer.load_stream_state_dict(own["stream"])
        self.normalizer.load_state_dict(own["normalizer"])
        self.forecast, self.previous_field, self.step = own["forecast"], own["previous_field"], shared["step"]
        comin.print_info(f"restored {self.states.shared_path(stamp)} and the ranks' own states at step {self.step}")

    def _describe(self, stride: int) -> None:
        n_dry, s = self.normalizer.n_samples, self.sample_seconds
        model = self.trainer.model
        comin.print_info(f"sampling every {stride} ICON steps = {s} s")
        comin.print_info(f"dry run: {n_dry} sample steps = {n_dry * stride} ICON steps = {n_dry * s:.0f} s")
        comin.print_info(self.trainer.replay_buffer.describe())
        comin.print_info(model.forecaster.memory.describe())
        n_recon = sum(p.numel() for p in model.reconstructor.parameters())
        n_forecast = sum(p.numel() for p in model.forecaster.parameters())
        comin.print_info(f"reconstructor {n_recon:,} / forecaster {n_forecast:,} parameters")

    # --- ComIn entry points ------------------------------------------------------------------

    def get_variables(self) -> None:
        ep = [comin.EP_ATM_WRITE_OUTPUT_BEFORE]
        self.icon_var = comin.var_get(ep, (self.config.run.icon_var, DOMAIN_ID), READ)
        self.predict_var = comin.var_get(ep, ("var_predict", DOMAIN_ID), WRITE)
        self.forcing_vars = [comin.var_get(ep, (name, DOMAIN_ID), READ) for name in self.config.forcings.icon_fields]

    def sample_step(self) -> None:
        """Every ICON rank sees the same model time, so all take the same branches, as the collectives need."""
        now = _model_seconds()
        if round(now - self.start) % self.sample_seconds:
            return
        field = self.tokenizer.gather(self.icon_cells.read(self.icon_var))
        if not self.normalizer.update(field):
            return
        icon_fields = self.tokenizer.gather(self.icon_cells.read(*self.forcing_vars))
        if not self.forcings.fitted:
            self._start_training(now, icon_fields) #training starts after the dry run.
        verification = self._write_forecast(field)

        start = _synchronized_clock()
        levels = self.tokenizer.split(self.normalizer.normalize(field))
        stats = self.trainer.train_step(levels, self.forcings.levels(now, icon_fields), now)
        self.forecast = self._next_forecast(field, icon_fields, now + self.sample_seconds)
        self.previous_field = field
        train_s = _synchronized_clock() - start

        if stats:
            self._log({**stats, **verification, "train_s": train_s})
        self.step += 1
        if self.step % max(1, self._steps(self.config.run.save_interval_seconds)) == 0:
            self._save_checkpoint()

    def save_state(self) -> None:
        """Collective, at every ICON checkpoint: the state to go on from at this model time."""
        stamp = _stamp(comin.current_get_datetime())
        own = {
            "icon_ids": torch.from_numpy(self.tokenizer.icon_ids),
            "normalizer": self.normalizer.state_dict(),
            "stream": self.trainer.stream_state_dict(),
            "forecast": self.forecast,
            "previous_field": self.previous_field,
        }
        self.states.save(stamp, self._shared_state(), own)
        comin.print_info(f"state at step {self.step}, {comin.current_get_datetime()}: {self.states.shared_path(stamp)} and one file per rank")

    def close(self) -> None:
        dist.destroy_process_group()
        self.comm.Free()

    # --- one sample step ---------------------------------------------------------------------

    def _start_training(self, now: float, icon_fields: torch.Tensor) -> None:
        """Collective: the forcings' normalization, one mean/std per column over the globe."""
        std = self.normalizer.std
        comin.print_info(
            f"dry run done at {comin.current_get_datetime()}: per-cell mean/std of {self.config.run.icon_var} from "
            f"{self.normalizer.count} samples (rank 0 std {float(std.min()):.3g}-{float(std.max()):.3g}); "
            f"training starts once {self.config.forecaster.n_context} sample steps of context are cached"
        )
        self.forcings.fit(self.forcings.columns(now, icon_fields))
        comin.print_info(self.forcings.summary())

    def _write_forecast(self, field: torch.Tensor) -> dict:
        """Collective: the forecast made one sample step ago into ``var_predict``. Its RMSE against ``field``
        on this rank's own cells, and that of the forecast and of persistence over the globe; empty without a
        forecast."""
        if self.forecast is None:
            return {}
        self.icon_cells.write(self.predict_var, self.tokenizer.scatter(self.forecast))
        owned = slice(0, self.tokenizer.n_owned_cells)
        error = (self.forecast - field)[owned].square()
        persistence = (self.previous_field - field)[owned].square()
        sums = np.array([error.sum().item(), persistence.sum().item(), error.numel()], dtype=np.float64)
        self.comm.Allreduce(MPI.IN_PLACE, sums)
        return {
            "fc_rmse": float(error.mean().sqrt()),
            "fc_rmse_global": math.sqrt(sums[0] / sums[2]),
            "persist_rmse_global": math.sqrt(sums[1] / sums[2]),
        }

    def _next_forecast(self, field: torch.Tensor, icon_fields: torch.Tensor, seconds: float) -> torch.Tensor | None:
        """The field at ``seconds``, forecast from ``field``; ICON's forcing fields of now stand in for theirs."""
        increment = self.trainer.predict_increment(seconds, self.forcings.levels(seconds, icon_fields))
        return None if increment is None else field + self.tokenizer.join(increment) * self.normalizer.std

    def _level_name(self, zoom: int) -> str:
        return f"{'R2B' if zoom == 0 else 'r'}{self.config.grid.levels[0] + zoom}"

    def _log(self, row: dict) -> None:
        """One line per ``run.log_seconds``, the means of the rows since the last one."""
        self.log_rows.append(row)
        if len(self.log_rows) < max(1, self._steps(self.config.run.log_seconds)):
            return
        means = mean_stats(self.log_rows)
        self.log_rows.clear()

        def per_level(key):
            return f"{key}[" + " ".join(f"{self._level_name(z)}={v:.4g}" for z, v in means[key].items()) + "]"

        def group(key):
            return f"{key}[" + " ".join(f"{name}={value:.4g}" for name, value in means[key].items()) + "]"

        losses = " ".join(per_level(key) for key in ("recon", "state_ms", "latent_mse", "latent_persist"))
        comin.print_info(
            f"step={self.step} fc_rmse={means['fc_rmse']:.4f} fc_rmse_global={means['fc_rmse_global']:.4f} "
            f"persist_rmse_global={means['persist_rmse_global']:.4f} {losses} {group('replay')} {group('memory')} "
            f"train_s={means['train_s']:.2f} torch_peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.1f}"
        )

    def _shared_state(self) -> dict:
        """The state every rank has the same of."""
        return {**self.trainer.state_dict(), **self.forcings.state_dict(), "step": self.step}

    def _save_checkpoint(self) -> None:
        """The latest weights, overwritten; never read to go on, see `save_state`."""
        if self.comm.Get_rank() == 0:
            save_checkpoint(CHECKPOINT, {**self._shared_state(), "norm_mean": self.normalizer.mean, "norm_std": self.normalizer.std})
        comin.print_info(f"checkpoint at step {self.step}, {comin.current_get_datetime()}: {CHECKPOINT}")


plugin = Plugin(os.environ["MESSE_RF_CONFIG"])
comin.EP_SECONDARY_CONSTRUCTOR(plugin.get_variables)
comin.EP_ATM_WRITE_OUTPUT_BEFORE(plugin.sample_step)
comin.EP_ATM_CHECKPOINT_ENTER(plugin.save_state)
comin.EP_DESTRUCTOR(plugin.close)
