"""Continuous RocketSim scheduling between the two frozen evaluation boundaries."""
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
from copy import copy
from dataclasses import replace
from queue import SimpleQueue
from threading import Event

import numpy as np
import torch

from academy_workers import WORKER_LIMIT, MemoryPressure, league_capacity
from league_large_cpu import Policy


def _weight_views(storage, layout):
    """Each read-only NumPy view keeps the CPU mapping alive in its process."""
    data = np.frombuffer(memoryview(storage.numpy()).toreadonly(), dtype=np.float32)
    return {name: data[start:end].reshape(shape) for name, start, end, shape in layout}


class _SharedWeights(dict):
    """Pack one validated frozen network into a single process-pool allocation."""

    def __init__(self, weights):
        # Cache-line alignment also keeps consecutive layers independent.
        self.layout = []
        offset = 0
        for key, layer in weights.items():
            self.layout.append((key, offset, offset+layer.size, layer.shape))
            offset += (layer.size+15)//16*16
        self.storage = torch.empty(offset, dtype=torch.float32, device="cpu").share_memory_()
        flat = self.storage.numpy()
        for key, start, end, shape in self.layout:
            flat[start:end].reshape(shape)[:] = weights[key]
        super().__init__(_weight_views(self.storage, self.layout))

    def __reduce__(self):
        # The process pool's Torch reducer passes a handle, never the array
        # contents. Unpack as an ordinary dict, without Policy's copying init.
        return _weight_views, (self.storage, self.layout)


def _shared_driver(driver):
    if not isinstance(getattr(driver, "design", None), Policy):
        return driver
    design = copy(driver.design)
    design.w = _SharedWeights(design.w)
    return replace(driver, design=design)


class Round:
    """One producer for completed games. Only the trainer edits the checkpoint."""

    def __init__(self, pool, workers, jobs, completed, function, home, token, drivers):
        self.pool, self.workers = pool, workers
        self.jobs, self.function = jobs, function
        self.home, self.token, self.drivers = home, token, drivers
        self.ready, self.stop = SimpleQueue(), Event()
        self.remaining = set(range(len(jobs))) - set(completed)

    def run(self):
        # Only the round and active games own these CPU mappings. Checkpoints,
        # the learning model and each car's mutable history stay independent.
        original = self.drivers
        if self.workers > 1 and len(self.remaining) > 1:
            try:
                self.drivers = tuple(_shared_driver(d) for d in original)
            except (OSError, MemoryError, RuntimeError) as exc:
                print(f"Using private assessment weights after sharing failed: {exc}", flush=True)
            else:
                size = sum(d.design.w.storage.nbytes for d, old in zip(self.drivers, original)
                           if d is not old)
                if size:
                    print(f"Sharing {size/2**20:.1f} MiB of frozen assessment weights.", flush=True)
        try:
            self._run(original)
        finally:
            self.drivers = original

    def _run(self, original):
        for attempt in range(2):
            try:
                self._play()
                return
            except (BrokenProcessPool, MemoryPressure) as exc:
                # Keep verified full games. Restart incomplete ones on the
                # same draws, including after a process hits the memory limit.
                self.pool.close()
                if attempt or self.stop.is_set():
                    raise
                # A worker unable to attach a mapping can die while unpickling.
                # Retry the same unfinished draws with ordinary private arrays.
                if isinstance(exc, BrokenProcessPool):
                    self.drivers = original
                # Reopening the whole pool needs more Windows commit than
                # continuing one game. Recheck each smaller launch size under
                # the same limits. The trainer can add workers again later.
                for count in range(self.workers, 0, -1):
                    try:
                        league_capacity(count)
                        self.workers = count
                        break
                    except MemoryPressure:
                        if count == 1:
                            raise
                self.pool.restarts += 1
                print(f"Restarting assessment workers after {type(exc).__name__}.", flush=True)

    def _priority(self, index):
        # Start the expensive games first so that short games can fill gaps
        # at the end of a round. The draw, color and opponent never change.
        size, _, _, matchup = self.jobs[index]
        return size*(2 if matchup == "headToHead" else 1), -index

    def _lane_limit(self):
        # The trainer estimates capacity on a different thread. Windows
        # commit can fall before the assessment actually opens new lanes.
        # A declined expansion must not tear down healthy in-flight games.
        existing = len(self.pool.lanes)
        requested = min(self.workers, max(existing, len(self.remaining)))
        for count in range(requested, existing, -1):
            try:
                self.pool.open_lanes(count)
                return count
            except MemoryPressure:
                if count == 1:
                    raise
        if requested > existing:
            league_capacity()  # Existing games must still be safe to run.
        return min(requested, existing)

    def _play(self):
        pool = self.pool
        active, running = {}, {}
        pending = sorted(self.remaining, key=self._priority)
        while self.remaining:
            if not self.stop.is_set():
                limit = self._lane_limit()
                for lane in range(limit):
                    if lane in running:
                        continue
                    if lane in active:
                        # Continue the live generator. No need to transfer
                        # either frozen network again on each ten-second slice.
                        index, drivers = active[lane], (None, None)
                    else:
                        if not pending:
                            # A LAN game lowered the worker ceiling. Only move
                            # a parked arena if it would otherwise be stranded.
                            parked = next((j for j in active if j >= limit and j not in running), None)
                            if parked is None:
                                continue
                            pending.append(active.pop(parked))
                        index, drivers = pending.pop(), self.drivers
                        active[lane] = index
                    job = self.home, self.token, index, self.jobs[index], *drivers
                    running[lane] = pool.submit_slice(lane, self.function, job)
            if not running:
                if self.stop.is_set():
                    return
                raise RuntimeError("Assessment workers stranded an unfinished game")
            done, _ = wait(tuple(running.values()), return_when=FIRST_COMPLETED)
            for lane, future in list(running.items()):
                if future not in done:
                    continue
                del running[lane]
                size, row = future.result()
                pool.sizes[lane] = size
                if size >= WORKER_LIMIT:
                    raise MemoryPressure("Assessment worker reached 3 GiB")
                if row[0] != active[lane]:
                    raise ValueError("Unexpected assessment result")
                if row[1] is not None:
                    self.remaining.remove(active.pop(lane))
                    self.ready.put(row)
            league_capacity()
