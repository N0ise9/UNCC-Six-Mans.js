"""Independent driving fields. Only the parent holds the GPU and optimizer."""
import numpy as np
import torch

from academy_drive import BANDS, HZ, simulate
from academy_workers import SimulationPool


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


class DrivingFields(SimulationPool):
    def run(self, attempts, sample, policy, collect, practice):
        count = len(attempts)
        # Odd-sized CPU linear layers can round differently from the even
        # full batch. In a long drive a tiny input change can alter a stop.
        # Split learned policies on pairs and run odd courses intact.
        learned = isinstance(policy.model, torch.nn.Module)
        stride = 2 if learned else 1
        workers = min(self.workers, count // stride)
        if workers <= 1 or count % stride:
            result = self.wave(simulate, [(attempts, sample, policy, collect)])[0]
            self.completed(practice, 1)
            return result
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
        result = _join(self.wave(simulate, jobs), sampled, collect)
        self.completed(practice, workers)
        return result
