"""Moving cell values between ranks by global cell id, like YAXT's ``xt_redist``."""

from dataclasses import dataclass

import numpy as np
import torch


def _offsets(counts: np.ndarray) -> list[int]:
    return [0, *np.cumsum(counts)[:-1].tolist()]


def _route(comm, columns: list[np.ndarray], dest: np.ndarray):
    """Collective: row ``i`` of every int64 array of ``columns`` to rank ``dest[i]``.
    The received arrays, grouped by source rank, and the source of every row."""
    size = comm.Get_size()
    order = np.argsort(dest, kind="stable")
    send_counts = np.bincount(dest, minlength=size)
    recv_counts = np.empty_like(send_counts)
    comm.Alltoall(send_counts, recv_counts)
    received = []
    for column in columns:
        recv = np.empty(recv_counts.sum(), dtype=np.int64)
        comm.Alltoallv(
            [np.ascontiguousarray(column[order], dtype=np.int64), (send_counts, _offsets(send_counts))],
            [recv, (recv_counts, _offsets(recv_counts))],
        )
        received.append(recv)
    return received, np.repeat(np.arange(size), recv_counts)


def _positions(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Position in ``ids`` (unique) of every id of ``wanted``."""
    order = np.argsort(ids)
    return order[np.searchsorted(ids[order], wanted)]


@dataclass(frozen=True)
class Redistribution:
    """Each rank names, by global id, the cells it ``has`` (the rows of the array it
    passes to :meth:`exchange`) and the cells it ``needs`` (the rows it gets back).
    Every needed cell is had by exactly one rank and may be needed by several."""

    comm: object
    send_rows: torch.Tensor  # rows of the had array, grouped by destination rank
    send_counts: np.ndarray
    recv_counts: np.ndarray
    recv_rows: torch.Tensor  # row of the needed array of every received cell

    @classmethod
    def build(cls, comm, have: np.ndarray, need: np.ndarray, n_cells: int, device: torch.device) -> "Redistribution":
        """Collective. ``have``, ``need``: global ids in ``[0, n_cells)``. A distributed
        directory as in YAXT: rank ``id * size // n_cells`` learns who has cell ``id``,
        is asked for it by whoever needs it, and passes the requests on."""
        size = comm.Get_size()
        have, need = np.asarray(have, dtype=np.int64), np.asarray(need, dtype=np.int64)
        assert len(np.unique(need)) == len(need), "a rank needs a cell twice"
        (listed,), holder = _route(comm, [have], have * size // n_cells)
        assert len(np.unique(listed)) == len(listed), "a cell is had by two ranks"
        (asked,), asker = _route(comm, [need], need * size // n_cells)
        assert np.isin(asked, listed).all(), "a needed cell is had by no rank"
        (wanted, wanted_by), _ = _route(comm, [asked, asker], holder[_positions(listed, asked)])
        order = np.lexsort((wanted, wanted_by))
        wanted, wanted_by = wanted[order], wanted_by[order]
        (arrived,), source = _route(comm, [wanted], wanted_by)
        return cls(
            comm=comm,
            send_rows=torch.as_tensor(_positions(have, wanted), device=device),
            send_counts=np.bincount(wanted_by, minlength=size),
            recv_counts=np.bincount(source, minlength=size),
            recv_rows=torch.as_tensor(_positions(need, arrived), device=device),
        )

    def exchange(self, values: torch.Tensor) -> torch.Tensor:
        """Collective: (len(have), k) values -> (len(need), k) float32. MPI reads and
        writes the tensors where they are (CUDA-aware MPI on the GPU)."""
        send = values[self.send_rows].float().contiguous()
        k = send.shape[1]
        recv = send.new_empty((int(self.recv_counts.sum()), k))
        if send.is_cuda:  # MPI does not wait for the CUDA stream
            torch.cuda.current_stream(send.device).synchronize()
        self.comm.Alltoallv(
            [send, (self.send_counts * k, _offsets(self.send_counts * k))],
            [recv, (self.recv_counts * k, _offsets(self.recv_counts * k))],
        )
        needed = torch.empty_like(recv)
        needed[self.recv_rows] = recv
        return needed
