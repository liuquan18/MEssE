"""ComIn plugin: trains the reconstructor and the forecaster (model.py) while ICON runs, one DDP
rank per ICON work rank and GPU, with the settings of the YAML file named by MESSE_RF_CONFIG.

Every sample interval of model time: first a dry run for the per-cell mean/std of the field, then
one update and the forecast for the next sample step, which goes to ``var_predict`` then.
"""

import os
import shutil
import time

import comin
import numpy as np
import torch
import torch.distributed as dist
from fieldspacenn.src.data.normalizer import MeanStdNormalizer
from mpi4py import MPI

from messe.common_utils.icon_data import OwnedCells, parse_icon_datetime, sample_interval, start_ddp
from messe.common_utils.nested_grid import build_ml_grid
from messe.common_utils.training import RunningMeanStd, mean_stats, save_checkpoint
from messe.reconstructor_forecaster.config import load_config
from messe.reconstructor_forecaster.forcings import static_forcings, toa_insolation
from messe.reconstructor_forecaster.icon_tokenizer import Forcings, IconTokenizer
from messe.reconstructor_forecaster.model import OnlineReconstructorForecaster

DOMAIN_ID = 1
DEVICE = torch.device("cuda", 0)
SEED = 42
CHECKPOINT = os.path.abspath(os.path.join("saved_models", "fieldspace_rf_online.pt"))
READ = comin.COMIN_FLAG_READ | comin.COMIN_FLAG_DEVICE
WRITE = comin.COMIN_FLAG_WRITE | comin.COMIN_FLAG_DEVICE


def _model_seconds() -> float:
    return parse_icon_datetime(comin.current_get_datetime()).timestamp()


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
        ml_grid = build_ml_grid(config.grid.dir, levels[0], levels[-1])
        self.tokenizer = IconTokenizer.build(self.comm, self.icon_cells, ml_grid, levels, config.grid.ghost_rings)
        for line in self.tokenizer.summary():
            comin.print_info(line)
        self.lon, self.lat = self.tokenizer.mgrids[-1]["coords"].to(DEVICE).T
        surface_height = self.icon_cells.rows(np.asarray(cells.hhl)[:, -1:])
        self.static_forcing = static_forcings(config.forcings.statics, self.tokenizer, surface_height)

        self.start = parse_icon_datetime(comin.descrdata_get_simulation_interval().run_start).timestamp()
        stride, self.sample_seconds = sample_interval(config.run.sample_seconds, comin.descrdata_get_timesteplength(DOMAIN_ID))
        self.normalizer = RunningMeanStd(self._steps(config.run.dry_run_seconds))
        self.forcing_normalizer: MeanStdNormalizer | None = None
        torch.manual_seed(SEED)
        self.trainer = OnlineReconstructorForecaster(
            self.tokenizer.mgrids, config, self.sample_seconds, DEVICE, n_owned=self.tokenizer.n_owned_tokens
        )
        self.step = self._restore()
        self.forecast: torch.Tensor | None = None
        self.log_rows: list[dict] = []
        self._describe(stride)

        self.icon_var = self.predict_var = None
        self.forcing_vars = []
        comin.var_request_add(("var_predict", DOMAIN_ID), lmodexclusive=True)
        comin.request_metadata(("var_predict", DOMAIN_ID)).update(zaxis_id=comin.COMIN_ZAXIS_2D)

    def _steps(self, seconds: float) -> int:
        return int(seconds // self.sample_seconds)

    def _restore(self) -> int:
        """The trainer from the checkpoint, if there is one; the sample step to go on from."""
        if not os.path.exists(CHECKPOINT):
            return 0
        checkpoint = torch.load(CHECKPOINT, map_location=DEVICE)
        self.trainer.load_state_dict(checkpoint)
        comin.print_info(f"restored {CHECKPOINT} at step {checkpoint['step']}")
        return checkpoint["step"]

    def _describe(self, stride: int) -> None:
        f, s = self.config.forecaster, self.sample_seconds
        n_dry, n_replay, n_memory = self.normalizer.n_samples, self._steps(f.replay_seconds), self._steps(f.memory_seconds)
        model = self.trainer.model
        comin.print_info(f"sampling every {stride} ICON steps = {s} s")
        comin.print_info(f"dry run: {n_dry} sample steps = {n_dry * stride} ICON steps = {n_dry * s:.0f} s")
        comin.print_info(
            f"latent replay: keeps the last {n_replay} windows = {n_replay * s:.0f} s "
            f"({n_replay + f.n_context} latents, each stored once), draws {f.replay_batch} per update; "
            f"windows from the first {f.replay_skip_seconds:.0f} s after the dry run are never replayed"
        )
        comin.print_info(
            f"key/value memory (last forecaster block, live window and written forecast only): reads the top "
            f"{f.memory_topk} entries of each cell's 13-cell window from the {n_memory} sample steps before its "
            f"context, at first only from the last {self._steps(f.memory_initial_seconds)}, widened linearly over the "
            f"first {self._steps(f.memory_span_warmup_seconds)} updates that read the memory; updates in the first {f.memory_skip_seconds:.0f} s after the dry run are not stored; gate "
            f"learning rate {f.memory_gate_lr:g}, ramped over the first "
            f"{self._steps(f.memory_gate_lr_warmup_seconds)} updates that read the memory"
            if model.forecaster.memory is not None
            else "key/value memory: off"
        )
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
        """Every ICON rank sees the same model time, so all take the same branches, as the
        collectives need."""
        now = _model_seconds()
        if round(now - self.start) % self.sample_seconds:
            return
        field = self.tokenizer.gather(self.icon_cells.read(self.icon_var))
        if not self.normalizer.update(field):
            return
        icon_forcing = self.tokenizer.gather(self.icon_cells.read(*self.forcing_vars))
        if self.forcing_normalizer is None:
            self.forcing_normalizer = self._start_training(now, icon_forcing)
        fc_rmse = self._write_forecast(field)

        start = _synchronized_clock()
        levels = self.tokenizer.split(self.normalizer.normalize(field))
        stats = self.trainer.train_step(levels, self._forcing_levels(now, icon_forcing), now)
        self.forecast = self._next_forecast(field, icon_forcing, now + self.sample_seconds)
        train_s = _synchronized_clock() - start

        if stats:
            self._log({**stats, "fc_rmse": fc_rmse, "train_s": train_s})
        self.step += 1
        if self.step % max(1, self._steps(self.config.run.save_interval_seconds)) == 0:
            self._save_checkpoint()

    def close(self) -> None:
        dist.destroy_process_group()
        self.comm.Free()

    # --- one sample step ---------------------------------------------------------------------

    def _forcings(self, seconds: float, icon_forcing: torch.Tensor) -> torch.Tensor:
        """(n_cells, n_forcings) at ``seconds``. ICON's own fields are only known now."""
        insolation = [toa_insolation(seconds, self.lon, self.lat)[:, None]] if self.config.forcings.insolation else []
        return torch.cat([icon_forcing, *insolation, self.static_forcing], dim=1)

    def _forcing_levels(self, seconds: float, icon_forcing: torch.Tensor) -> Forcings:
        return self.tokenizer.means(self.forcing_normalizer.normalize(self._forcings(seconds, icon_forcing)))

    def _start_training(self, now: float, icon_forcing: torch.Tensor) -> MeanStdNormalizer:
        """Collective: the normalizer of the forcings, one mean/std each over the globe."""
        std = self.normalizer.std
        comin.print_info(
            f"dry run done at {comin.current_get_datetime()}: per-cell mean/std of {self.config.run.icon_var} from "
            f"{self.normalizer.count} samples (rank 0 std {float(std.min()):.3g}-{float(std.max()):.3g}); "
            f"training starts once {self.config.forecaster.n_context} sample steps of context are cached"
        )
        mean, std = self._global_mean_std(self._forcings(now, icon_forcing))
        columns = list(zip(self.config.forcings.names, mean.tolist(), std.tolist(), strict=True))
        comin.print_info("forcings (mean±std over all cells): " + " ".join(f"{n}={m:.4g}±{s:.4g}" for n, m, s in columns))
        if flat := [name for name, m, s in columns if s <= 1e-6 * (1 + abs(m))]:
            raise RuntimeError(f"forcings without spread over the globe, read wrongly? {flat}")
        return MeanStdNormalizer({"mean": mean, "std": std}, {})

    def _global_mean_std(self, field: torch.Tensor):
        """Collective: mean and std of every column over all ICON cells."""
        owned = field[: self.tokenizer.n_owned_cells].double()
        sums = torch.stack([owned.sum(dim=0), owned.square().sum(dim=0)]).cpu().numpy()
        self.comm.Allreduce(MPI.IN_PLACE, sums)
        mean, mean_square = torch.from_numpy(sums).to(DEVICE) / self.comm.allreduce(len(owned))
        return mean.float(), (mean_square - mean**2).clamp(min=1e-12).sqrt().float()

    def _write_forecast(self, field: torch.Tensor) -> float | None:
        """Collective: the forecast made one sample step ago into ``var_predict``; its RMSE
        against ``field``, None without one."""
        if self.forecast is None:
            return None
        self.icon_cells.write(self.predict_var, self.tokenizer.scatter(self.forecast))
        error = (self.forecast - field)[: self.tokenizer.n_owned_cells]
        return float(error.square().mean().sqrt())

    def _next_forecast(self, field: torch.Tensor, icon_forcing: torch.Tensor, seconds: float) -> torch.Tensor | None:
        increment = self.trainer.predict_increment(seconds, self._forcing_levels(seconds, icon_forcing))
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

        losses = " ".join(per_level(key) for key in ("recon", "state_ms", "latent_mse", "latent_persist"))
        if "memory" in means:
            losses += " memory[" + " ".join(f"{key}={value:.4g}" for key, value in means["memory"].items()) + "]"
        comin.print_info(
            f"step={self.step} fc_rmse={means['fc_rmse']:.4f} {losses} "
            f"train_s={means['train_s']:.2f} torch_peak_GiB={torch.cuda.max_memory_allocated() / 2**30:.1f}"
        )

    def _save_checkpoint(self) -> None:
        if self.comm.Get_rank() == 0:
            save_checkpoint(CHECKPOINT, {
                **self.trainer.state_dict(),
                "step": self.step,
                "norm_mean": self.normalizer.mean,
                "norm_std": self.normalizer.std,
                "forcings": self.config.forcings.names,
                "forcing_mean": self.forcing_normalizer.mean,
                "forcing_std": self.forcing_normalizer.std,
            })
        comin.print_info(f"checkpoint at step {self.step}, {comin.current_get_datetime()}: {CHECKPOINT}")


plugin = Plugin(os.environ["MESSE_RF_CONFIG"])
comin.EP_SECONDARY_CONSTRUCTOR(plugin.get_variables)
comin.EP_ATM_WRITE_OUTPUT_BEFORE(plugin.sample_step)
comin.EP_DESTRUCTOR(plugin.close)
