"""Publish aggregate live counters without doing file I/O in the driving loop."""
import os
from functools import cache
from threading import Condition, Thread

from policy import save_snapshot
from runtime_version import receipt


class LiveCounters:
    def __init__(self, path):
        self.path = path
        self.ready = Condition()
        self.pending = {}
        self.closed = False
        self.worker = Thread(target=self._write, name="Norm dashboard", daemon=True)
        self.worker.start()

    def publish(self, model, *, copies=None):
        # Never hand the worker mutable training state or any game observations.
        samples = {"touch": 0, "read": 0}
        for key, row in model.skills.items():
            samples[key.partition("/")[0]] += row[0] + row[3]
        payload = {"version": 1, "pid": os.getpid(), "counts": dict(model.counts),
                   "situations": len(model.values), "samples": samples}
        if copies is not None:
            payload["copies"] = {"blue": copies[0], "orange": copies[1]}
        self._queue(self.path, payload)

    def runtime(self, replays):
        payload = receipt(replays)
        if payload:
            self._queue(self.path.with_name("runtime.json"), payload)

    def _queue(self, path, payload):
        with self.ready:
            # If the disk is slow, keep only the newest report of each kind.
            self.pending[path] = payload
            self.ready.notify()

    def _write(self):
        confirmed = None
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                batch, self.pending = self.pending, {}
            for path, payload in batch.items():
                if path != self.path and payload == confirmed:
                    continue
                try:
                    save_snapshot(path, payload)
                    if path != self.path:
                        confirmed = payload
                except (OSError, TypeError, ValueError):
                    # Retry at the next report. Never acknowledge a failed write.
                    pass

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify()
        self.worker.join()


@cache
def dashboard(path):
    # A new driver in the same bot process can reuse the one writer.
    try:
        return LiveCounters(path)
    except (OSError, RuntimeError):
        return None
