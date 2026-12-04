"""Online training of `ReconstructorForecaster` on one rank's patch, one update per sample step:

    L_recon  = per-level MSE(D(E(x_t)), x_t), for the reconstructor;
    L_latent = per-level MSE(ĉ_t, c̄_t) over the live window and chunks drawn from the replay buffer, for
               the forecaster.

Both in one backward, but no gradient crosses between the models: the frozen copy encodes every latent
the forecaster sees, so its latent space moves slowly. Ghost tokens after the first ``n_owned`` are seen
by the blocks but left out of the losses and the logged values.
"""

import torch
import torch.distributed as dist
import torch.nn as nn
from fieldspacenn.src.utils.losses import MGMultiLoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR

from messe.common_utils.training import linear_ramp
from messe.reconstructor_forecaster.config import Config, sample_steps
from messe.reconstructor_forecaster.icon_tokenizer import ForcingLevels, Levels
from messe.reconstructor_forecaster.latent_replay import ReplayBuffer, Window, stack_windows
from messe.reconstructor_forecaster.model import ReconstructorForecaster


def warmup(n_updates: int):
    """A function of an update count n (from 0): the learning-rate factor (n + 1) / ``n_updates``, at most 1."""
    return lambda n: linear_ramp(n + 1, 0, n_updates)


class OnlineReconstructorForecaster:
    """:class:`ReconstructorForecaster` trained by one :meth:`train_step` per sample step of
    ``sample_seconds``; ``n_owned``: the patch's own tokens, before its ghosts. One optimizer, three param
    groups, each with a linear learning-rate warm-up: the reconstructor and the forecaster's blocks from the
    first update, the memory's gates and score scales from the first update that reads the memory."""

    def __init__(self, mgrids, config: Config, sample_seconds: float, device: torch.device, n_owned: int):
        self.device, self.n_owned, self.sample_seconds = device, n_owned, sample_seconds
        self.grad_clip = config.training.grad_clip
        # FieldSpaceNN makes device-less tensors in GridLayer and in forward passes.
        mgrids = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in grid.items()} for grid in mgrids]
        with torch.device(device):
            self.model = ReconstructorForecaster(mgrids, config, sample_seconds)
        distributed = dist.is_initialized()  # not in the unit tests
        self.ddp_model = DDP(self.model, broadcast_buffers=False) if distributed else self.model  # patches differ

        def steps(seconds: float) -> int:
            return sample_steps(seconds, sample_seconds)

        memory = self.model.forecaster.memory
        gate_warmup = warmup(steps(config.memory.gate_lr_warmup_seconds))
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.model.reconstructor.parameters(), "lr": config.reconstructor.lr},
                {"params": self.model.forecaster.blocks.parameters(), "lr": config.forecaster.lr},
                # at the forecaster's rate a gate would move only ~lr per update
                {"params": memory.parameters(), "lr": config.memory.gate_lr},
            ]
        )
        self.scheduler = LambdaLR(
            self.optimizer,
            [
                warmup(steps(config.reconstructor.lr_warmup_seconds)),
                warmup(steps(config.forecaster.lr_warmup_seconds)),
                lambda n: gate_warmup(memory.n_reads),
            ],
        )
        self.level_loss = MGMultiLoss({str(z): {"MSE_loss": 1.0} for z in self.model.zooms})
        generator = torch.Generator().manual_seed(dist.get_rank() if distributed else 0)
        self.replay_buffer = ReplayBuffer.of(config.replay, config.forecaster.n_context, sample_seconds, generator)

    def state_dict(self) -> dict:
        """What every rank has the same of."""
        return {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])

    def stream_state_dict(self) -> dict:
        """This rank's own part, which follows its patch's data: the replay buffer and the key/value memory."""
        return {"replay": self.replay_buffer.state_dict(), "memory": self.model.forecaster.memory.stream_state_dict()}

    def load_stream_state_dict(self, state: dict) -> None:
        self.replay_buffer.load_state_dict(state["replay"], self.device)
        self.model.forecaster.memory.load_stream_state_dict(state["memory"], self.device)

    def _owned(self, levels: Levels) -> Levels:
        return {z: t[:, :, :, : self.n_owned * 4**z] for z, t in levels.items()}

    def _loss(self, output: Levels, target: Levels):
        """The sum of the per-level MSEs on the owned cells, and each of them for the log."""
        total, parts = self.level_loss(self._owned(output), self._owned(target))
        return total, {z: float(parts[f"group0_level{z}_var0_MSE_loss"]) for z in target}

    def _mean_square(self, levels: Levels) -> dict[int, float]:
        return {z: float(t.square().mean()) for z, t in self._owned(levels).items()}

    def train_step(self, levels: Levels, forcings: ForcingLevels, seconds: float) -> dict:
        """One update on the normalized field and forcings valid at ``seconds`` once the context is full,
        then their frozen latent joins the context. The per-level losses with their references
        (``state_ms``: the loss of predicting zero, ``latent_persist``: of persistence), the replay buffer
        and the memory; empty while the context fills."""
        self.model.train()
        with torch.device(self.device):
            with torch.no_grad():
                latent = self.model.encode_frozen(levels, forcings)
            forecaster_forcings = self.model.forecaster_forcings(forcings)
            stats = {}
            if self.replay_buffer.context_full:
                stats = self._update(levels, forcings, self.replay_buffer.window(latent, forecaster_forcings, seconds))
            self.replay_buffer.append(seconds, latent, forecaster_forcings)
        return stats

    def _update(self, levels: Levels, forcings: ForcingLevels, live: Window) -> dict:
        buffer = self.replay_buffer
        batch = stack_windows([live, *buffer.sample()])
        recon, forecast = self.ddp_model(levels, forcings, batch)
        loss_recon, recon_parts = self._loss(recon, levels)
        loss_latent, latent_parts = self._loss(forecast, batch.target)
        self.optimizer.zero_grad(set_to_none=True)
        (loss_recon + loss_latent).backward()
        norms = [nn.utils.clip_grad_norm_(group["params"], self.grad_clip) for group in self.optimizer.param_groups]
        if all(torch.isfinite(norm) for norm in norms):  # gradients are averaged, so every rank agrees
            self.optimizer.step()
            self.model.frozen.update_parameters(self.model.reconstructor)
        self.scheduler.step()

        persistence = {z: batch.target[z] - batch.context[z][:, :, -1:] for z in batch.target}
        return {
            "recon": recon_parts,
            "state_ms": self._mean_square(levels),
            "latent_mse": latent_parts,
            "latent_persist": self._mean_square(persistence),
            "replay": {"span_d": buffer.span() * self.sample_seconds / 86400, "chunks": len(buffer.chunks)},
            "memory": self.model.forecaster.memory.stats(self.n_owned),
        }

    @torch.no_grad()
    def predict_increment(self, seconds: float, forcings: ForcingLevels) -> Levels | None:
        """D̄(ĉ) - D̄(c̄_latest), the normalized change from the latest state to ``seconds``; None while the
        context fills. ``forcings``: those at ``seconds`` as far as known. Both decodes use them, so
        anything the decoder does with them cancels (job 28418236)."""
        if not self.replay_buffer.context_full:
            return None
        self.model.eval()
        _, latest, _ = self.replay_buffer.latest
        with torch.device(self.device):
            window = self.replay_buffer.window({}, self.model.forecaster_forcings(forcings), seconds)
            forecast = self.model.decode_frozen(self.model.forecast(stack_windows([window])), forcings)
            last = self.model.decode_frozen(latest, forcings)
            return {z: forecast[z] - last[z] for z in forecast}
