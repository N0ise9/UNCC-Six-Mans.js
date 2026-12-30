"""Shared CPU simulation workers and memory limits for the entire Academy."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import ctypes
import multiprocessing
import os
from functools import lru_cache

import psutil
import torch


DEFAULT_WORKERS = 12
MIB = 1 << 20
GIB = 1 << 30
WORKER_LIMIT = 3 * GIB
TRAINER_LIMIT = 8 * GIB


class MemoryPressure(Exception):
    """Stop at the last complete checkpoint before exhausting host memory."""


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("totalPhysical", "availablePhysical",
                                           "totalCommit", "availableCommit", "totalVirtual",
                                           "availableVirtual", "extendedVirtual")]


def _available():
    if os.name == "nt":
        # The Windows commit limit includes the page file. A machine can run
        # out of committed memory even while physical RAM remains available.
        status = _MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise MemoryPressure("Cannot check Windows memory headroom")
        return status.availablePhysical, status.availableCommit
    return psutil.virtual_memory().available, None


def _private():
    info = psutil.Process().memory_info()
    return getattr(info, "private", info.rss)


def require_capacity(launching=0, *, trainer_limit=TRAINER_LIMIT):
    physical, commit = _available()
    if _private() >= trainer_limit:
        raise MemoryPressure(f"Trainer reached {trainer_limit // GIB} GiB of private system memory")
    if physical < (3 + launching) * GIB:
        raise MemoryPressure(f"Only {physical / GIB:.1f} GiB of RAM available")
    if commit is not None and commit < (8 + 2 * launching) * GIB:
        raise MemoryPressure(f"Only {commit / GIB:.1f} GiB of Windows commit available")


@lru_cache(maxsize=1)
def league_trainer_limit():
    # Only the league keeps three CUDA arenas and their captured graphs
    # resident. Their host allocations count toward process private bytes.
    installed = psutil.virtual_memory().total
    return max(TRAINER_LIMIT, min(16, installed // (3 * GIB)) * GIB)


def league_capacity(launching=0):
    require_capacity(launching, trainer_limit=league_trainer_limit())


def league_memory():
    physical, commit = _available()
    return dict(privateMiB=round(_private()/MIB), limitMiB=league_trainer_limit()//MIB,
                freeMiB=physical//MIB, commitFreeMiB=None if commit is None else commit//MIB)


def _init_worker():
    torch.set_num_threads(1)


def _dispatch(function, job):
    result = function(*job)
    return _private(), result


class SimulationPool:
    """One persistent process per slice, with only one bounded wave in flight."""

    def __init__(self, workers=DEFAULT_WORKERS, *, capacity_check=None):
        self.workers = workers
        self.capacity_check = capacity_check or require_capacity
        self.lanes = []
        self.sizes = {}
        self.restarts = 0
        self.replaced = False
        self.practice = self.evaluation = 0

    def close(self):
        for lane in self.lanes:
            lane.shutdown(wait=True, cancel_futures=True)
        self.lanes.clear()
        self.sizes.clear()

    def snapshot(self):
        return dict(workers=self.workers, practiceWorkers=self.practice,
                    evaluationWorkers=self.evaluation, restarts=self.restarts,
                    workerMiB=round(sum(self.sizes.values()) / MIB),
                    largestWorkerMiB=round(max(self.sizes.values(), default=0) / MIB),
                    trainerMiB=round(_private() / MIB))

    def completed(self, practice, count):
        # A lane owns exactly one process. Count it only after every result
        # from this practice batch or assessment has come back successfully.
        if practice:
            self.practice = count
        else:
            self.evaluation = count

    def open_lanes(self, count):
        """Reserve persistent processes once. One caller owns the pool at a time."""
        if not 1 <= count <= self.workers:
            raise ValueError("Invalid simulation lane count")
        self.capacity_check(max(0, count - len(self.lanes)))
        while len(self.lanes) < count:
            self.lanes.append(ProcessPoolExecutor(
                1, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker))

    def submit_slice(self, lane, function, job):
        """Run one independent simulation slice in its owning process."""
        return self.lanes[lane].submit(_dispatch, function, job)

    def wave(self, function, jobs, *, inference=None):
        if not 1 <= len(jobs) <= self.workers:
            raise ValueError("Expected at most one job per simulation worker")
        if self.workers == 1:
            self.capacity_check()
            result = function(*jobs[0])
            self.capacity_check()
            return [result]
        for retry in range(2):
            # A shared queue can send multiple short jobs to the first
            # process that starts, leaving other workers completely idle.
            self.open_lanes(len(jobs))
            try:
                if inference is None:
                    futures = [lane.submit(_dispatch, function, job) for lane, job in zip(self.lanes, jobs)]
                else:
                    futures = inference.submit(self.lanes, _dispatch, function, jobs)
                parts = [future.result() for future in futures]
            except (BrokenProcessPool, IndexError):
                # Nothing from an interrupted wave has reached the learner.
                self.close()
                if retry:
                    raise
                print("Restarting simulation workers to repeat the interrupted wave.", flush=True)
                self.restarts += 1
                continue
            self.sizes.update((i, size) for i, (size, _) in enumerate(parts))
            if max(self.sizes.values()) >= WORKER_LIMIT:
                self.close()
                if self.replaced:
                    raise MemoryPressure("Replacement worker also reached 3 GiB")
                print("Recycling simulation workers at the 3 GiB limit.", flush=True)
                self.restarts += 1
                self.replaced = True
            else:
                self.replaced = False
            self.capacity_check()
            return [result for _, result in parts]
