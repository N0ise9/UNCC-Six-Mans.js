"""Continuous RocketSim scheduling between the two frozen evaluation boundaries."""
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
from queue import SimpleQueue
from threading import Event

from academy_workers import WORKER_LIMIT, MemoryPressure, league_capacity


class Round:
    """One producer for completed games. Only the trainer edits the checkpoint."""

    def __init__(self, pool, workers, jobs, completed, function, home, token, drivers):
        self.pool, self.workers = pool, workers
        self.jobs, self.function = jobs, function
        self.home, self.token, self.drivers = home, token, drivers
        self.ready, self.stop = SimpleQueue(), Event()
        self.remaining = set(range(len(jobs))) - set(completed)

    def run(self):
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

    def _play(self):
        pool = self.pool
        active, running = {}, {}
        pending = sorted(self.remaining, key=self._priority)
        while self.remaining:
            limit = self.workers
            if not self.stop.is_set():
                if limit > len(pool.lanes):
                    pool.open_lanes(limit)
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
