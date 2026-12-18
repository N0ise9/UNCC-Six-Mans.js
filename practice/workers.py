"""Bounded process pool for independent, CPU-bound RocketSim trials."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from queue import Empty
from time import time

import psutil


def _neural_running(status):
    """Only yield the automatic background pool to a recent, live trainer."""
    try:
        report = json.loads(status.read_bytes())
        if not isinstance(report, dict):
            return False
        pid, updated = report.get("pid"), report.get("updated")
        return (report.get("phase") in ("warming", "learning")
                and type(updated) is int and 0 <= time() * 1000 - updated < 30000
                and type(pid) is int and 0 < pid < 2**31 and psutil.pid_exists(pid))
    except (OSError, ValueError):
        return False


def worker_limit(neural_status=None):
    if neural_status is not None and _neural_running(neural_status):
        return 1
    # Reserve cores for the game and the rest of the PC. Limit automatic
    # concurrency even on larger hosts, especially during a live match.
    physical = psutil.cpu_count(logical=False) or (psutil.cpu_count() or 2) // 2
    available = len(psutil.Process().cpu_affinity()) if psutil.WINDOWS else physical
    return max(1, min(4, physical // 2, available - 1))


def _init(messages, cancelled, background):
    global _messages, _cancelled
    _messages, _cancelled = messages, cancelled
    # Only intermediate snapshots use this queue. Final results, including
    # interrupted checkpoints, are returned reliably through the futures.
    _messages.cancel_join_thread()
    if background and psutil.WINDOWS:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def _work(run, key, job):
    def publish(done, snapshot):
        # Queue.put serializes later on another thread. Freeze this state
        # before the next drill starts changing its values and counts.
        _messages.put((key, done, deepcopy(snapshot)))
        return _cancelled.is_set()
    return run(job, publish)


class Workers:
    def __init__(self, limit, executor=None, messages=None):
        self.limit, self.executor, self.messages = limit, executor, messages

    def run(self, jobs, run, progress):
        """Run a phase. The calling process alone publishes checkpoints."""
        results = {}
        if self.executor is None:
            for key, job in jobs.items():
                done, snapshot, result = run(job, lambda n, row: progress(key, n, row))
                progress(key, done, snapshot)
                results[key] = result
                if result is None:
                    break
            return results

        # Start the most expensive modes first. Keys include the phase
        # and trial so a late progress message can never double-count.
        pending = {key: self.executor.submit(_work, run, key, jobs[key])
                   for key in sorted(jobs, key=lambda k: -k[0])}
        while pending:
            try:
                key, done, snapshot = self.messages.get(timeout=0.05)
                if key in pending:
                    progress(key, done, snapshot)
            except Empty:
                pass
            for key, future in list(pending.items()):
                if future.done():
                    done, snapshot, result = future.result()
                    progress(key, done, snapshot)
                    results[key] = result
                    del pending[key]
        return results


@contextmanager
def pool(limit, background=False):
    if not 1 <= limit <= 6:
        raise ValueError("Choose between one and six simulation workers")
    if limit == 1:
        yield Workers(1)
        return
    context = multiprocessing.get_context("spawn")
    messages, cancelled = context.Queue(), context.Event()
    try:
        with ProcessPoolExecutor(limit, mp_context=context, initializer=_init,
                                 initargs=(messages, cancelled, background)) as executor:
            try:
                yield Workers(limit, executor, messages)
            finally:
                cancelled.set()
    finally:
        messages.close()
