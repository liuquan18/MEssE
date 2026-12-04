"""An in-process communicator for the tests: one thread per rank, with
mpi4py's buffer semantics (numpy arrays and CPU torch tensors), so no MPI job
is needed. `run_ranks(size, fn)` runs ``fn(comm)`` on every rank."""

import threading

import numpy as np
import torch


class _Hub:
    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size)
        self.deposits = {}


class ThreadComm:
    """One rank of the communicator."""

    def __init__(self, hub, rank):
        self.hub, self.rank, self.calls = hub, rank, 0

    def Get_size(self):
        return self.hub.size

    def Get_rank(self):
        return self.rank

    def _rendezvous(self, payload):
        key = self.calls
        self.calls += 1
        self.hub.deposits[(key, self.rank)] = payload
        self.hub.barrier.wait(timeout=30)
        return [self.hub.deposits[(key, r)] for r in range(self.hub.size)]

    def allreduce(self, value):
        return sum(self._rendezvous(value))

    def Allreduce(self, sendbuf, recvbuf):
        recvbuf[...] = sum(self._rendezvous(np.array(sendbuf, copy=True)))

    def Barrier(self):
        self._rendezvous(None)

    def Allgather(self, sendbuf, recvbuf):
        sends = self._rendezvous(np.array(sendbuf, copy=True))
        for src in range(self.hub.size):
            recvbuf[src] = sends[src]

    def Alltoall(self, sendbuf, recvbuf):
        sends = self._rendezvous(np.array(sendbuf, copy=True))
        for src in range(self.hub.size):
            recvbuf[src] = sends[src][self.rank]

    def Alltoallv(self, send, recv):
        sendbuf, (scounts, sdispls) = send
        recvbuf, (rcounts, rdispls) = recv
        sends = self._rendezvous((np.asarray(sendbuf).ravel().copy(), list(scounts), list(sdispls)))
        flat = np.asarray(recvbuf).reshape(-1)  # shares the tensor's memory
        for src, (buf, counts, displs) in enumerate(sends):
            n = counts[self.rank]
            assert n == rcounts[src]
            flat[rdispls[src]: rdispls[src] + n] = buf[displs[self.rank]: displs[self.rank] + n]


def run_ranks(size, fn):
    """``fn(comm)`` on ``size`` ranks; their results, or the first error.
    Torch runs single-threaded meanwhile: its OpenMP pool, entered from several
    Python threads at once, crashed (segmentation fault in `patch_mgrid`)."""
    hub = _Hub(size)
    results, errors = [None] * size, []
    n_threads = torch.get_num_threads()

    def target(rank):
        torch.set_num_threads(1)
        try:
            results[rank] = fn(ThreadComm(hub, rank))
        except BaseException as e:  # noqa: BLE001 - re-raised below
            errors.append(e)
            hub.barrier.abort()

    threads = [threading.Thread(target=target, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    torch.set_num_threads(n_threads)
    if errors:
        raise errors[0]
    return results
