"""The boundary to ICON: the ranks as one DDP group, the cells a rank owns, and ICON's clock.

ComIn's arrays are read and written as torch tensors on their own device, through ComIn's
``__cuda_array_interface__`` (GPU) or the numpy buffer protocol (host), without copies.
"""

import datetime
import os
import socket
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

GPUS_PER_NODE = 4  # Levante's run wrapper gives node-local task i the GPU i % 4
NPROMA, BLOCK, LEVEL = 2, 3, 5  # comin.COMIN_DIM_SEMANTICS_*


def start_ddp(comm) -> None:
    """Collective: a DDP group of the ranks of ``comm``, each on its own GPU."""
    if comm.allreduce(int(os.environ["SLURM_LOCALID"]) >= GPUS_PER_NODE):
        raise RuntimeError(f"more than {GPUS_PER_NODE} ICON work ranks on a node: every work rank needs its own GPU")
    os.environ["MASTER_ADDR"] = comm.bcast(socket.gethostname())
    os.environ.setdefault("MASTER_PORT", "29500")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=comm.Get_rank(), world_size=comm.Get_size())


def _as_tensor(variable) -> torch.Tensor:
    """A ComIn variable as an (nproma, nlev, nblks) view. ComIn names its five axes in
    ``dim_semantics``: a 2D field is (nproma, nblks, 1, 1, 1), a 3D one (nproma, nlev, nblks, 1, 1)."""
    semantics = variable.dim_semantics
    used = [semantics.index(axis) for axis in (NPROMA, LEVEL, BLOCK) if axis in semantics]
    unused = [axis for axis in range(len(semantics)) if axis not in used]
    view = torch.as_tensor(variable).permute(*used, *unused)[(slice(None),) * len(used) + (0,) * len(unused)]
    return view.view(view.shape[0], -1, view.shape[-1])  # a view, never a copy: writes reach ICON


@dataclass(frozen=True)
class OwnedCells:
    """The ICON cells this rank owns, without its halo."""

    idx: torch.Tensor  # 0-based position in the block
    blk: torch.Tensor  # 0-based block
    ids: np.ndarray  # 0-based global ICON id

    @classmethod
    def of_domain(cls, cells, device: torch.device) -> "OwnedCells":
        """``cells``: ComIn's ``domain.cells`` of this rank."""
        decomp_domain = np.asarray(cells.decomp_domain)
        rows = np.flatnonzero(decomp_domain.ravel(order="F")[: cells.ncells] == 0)
        blk, idx = np.divmod(rows, decomp_domain.shape[0])
        ids = np.asarray(cells.glb_index, dtype=np.int64)[rows] - 1
        return cls(torch.as_tensor(idx, device=device), torch.as_tensor(blk, device=device), ids)

    def read(self, *variables) -> torch.Tensor:
        """(n_owned, levels of all ``variables``) float32 values of ComIn variables, side by side."""
        return self.rows(*(_as_tensor(variable) for variable in variables))

    def rows(self, *arrays) -> torch.Tensor:
        """(n_owned, levels of all ``arrays``) float32 values of (nproma, nlev, nblks) arrays,
        e.g. ``domain.cells.hhl``, side by side."""
        device = self.idx.device
        columns = [torch.as_tensor(array).to(device)[self.idx, :, self.blk].float() for array in arrays]
        return torch.cat([torch.empty(len(self.ids), 0, device=device), *columns], dim=1)

    def write(self, variable, values: torch.Tensor) -> None:
        """(n_owned, nlev) ``values`` into a ComIn variable, in place."""
        icon = _as_tensor(variable)
        icon[self.idx, :, self.blk] = values.to(icon.dtype)


def sample_interval(wanted_seconds: float, step_seconds: float) -> tuple[int, int]:
    """``(steps, seconds)`` of the whole number of ICON steps nearest to ``wanted_seconds``, at least one."""
    if step_seconds <= 0:
        raise ValueError(f"step_seconds must be positive, got {step_seconds}")
    stride = max(1, round(wanted_seconds / step_seconds))
    return stride, round(stride * step_seconds)


def parse_icon_datetime(iso: str) -> datetime.datetime:
    """``comin.current_get_datetime()`` as a UTC datetime, whole seconds."""
    whole_seconds = str(iso).split(".")[0].rstrip("Z")
    return datetime.datetime.strptime(whole_seconds, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.UTC)
