"""Independent driving fields. Only the parent holds the GPU and optimizer."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing

import numpy as np
import torch

from academy_drive import BANDS, HZ, simulate


def _init_worker():
    torch.set_num_threads(1)


def _join(parts, sampled, collect):
    """Restore global car IDs and the original time-major training order."""
    result = dict(total=sum(p["total"] for p in parts), passed=sum(p["passed"] for p in parts),
                  trace=parts[sampled]["trace"], radius=parts[0]["radius"],
                  groups={key: [sum(p["groups"][key][i] for p in parts) for i in range(2)]
                          for key in BANDS}, states=None, actions=None, owners=None, holding=None)
    for key in ("durations", "errors", "deadlines", "elapsed", "arrival", "efficiency", "stability",
                "holdBreaks", "holdTicks"):
        result[key] = np.concatenate([p[key] for p in parts])
    if collect:
        lengths = np.rint(result["elapsed"] * HZ).astype(np.intp)
        ticks = np.arange(lengths.max())[:, None]
        valid = ticks < lengths
        result["owners"] = valid.nonzero()[1].astype(np.int32)
        # The relative index at each live frame can be computed once for all
        # observation fields. Never feed a padding row into the optimizer.
        index = np.empty(valid.shape, dtype=np.intp)
        offset = column = 0
        for part in parts:
            end = column + part["total"]
            mask = valid[:, column:end]
            local = mask.nonzero()[1]
            if not np.array_equal(local, part["owners"]):
                raise ValueError("Driving field returned inconsistent decision ownership")
            index[:, column:end][mask] = np.arange(offset, offset + len(local))
            offset += len(local)
            column = end
        order = index[valid]
        for key in ("states", "actions", "holding"):
            result[key] = np.take(np.concatenate([p[key] for p in parts]), order, axis=0)
    return result


class DrivingFields:
    def __init__(self, workers):
        self.workers = workers
        self.pool = None

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None

    def run(self, attempts, sample, policy, collect):
        count = len(attempts)
        # Odd-sized CPU linear layers can round differently from the even
        # full batch. In a long drive a tiny input change can alter a stop.
        # Split learned policies on pairs and run odd courses intact.
        learned = isinstance(policy.model, torch.nn.Module)
        stride = 2 if learned else 1
        workers = min(self.workers, count // stride)
        if workers <= 1 or count % stride:
            return simulate(attempts, sample, policy, collect)
        if learned:
            policy.model.share_memory()
        jobs = []
        start = 0
        for i in range(workers):
            end = ((i+1) * count // (stride * workers)) * stride
            local = 0
            if start <= sample < end:
                sampled, local = i, sample - start
            jobs.append((attempts[start:end], local, policy.shard(start, end), collect))
            start = end
        for retry in range(2):
            if self.pool is None:
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init_worker)
            try:
                futures = [self.pool.submit(simulate, *job) for job in jobs]
                return _join([f.result() for f in futures], sampled, collect)
            except (BrokenProcessPool, IndexError):
                # Discard every partial result. A fresh pool repeats this exact
                # batch once, with identical frozen controls and spawn plans.
                self.close()
                if retry:
                    raise
                print("Restarting driving workers to repeat the interrupted batch.", flush=True)
