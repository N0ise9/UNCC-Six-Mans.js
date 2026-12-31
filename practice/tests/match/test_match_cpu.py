"""Exercise the LAN worker gate without running matches or touching live files."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, get_ident
from unittest import TestCase
from unittest.mock import patch

import match_train as train
from policy import save_snapshot


class MatchCpuTests(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.status = self.home / "match/play-status.json"

    def heartbeat(self, **changes):
        data = dict(version=1, pid=os.getpid(), phase="playing", generation=0,
                    updatedAt=datetime.now(timezone.utc).isoformat())
        save_snapshot(self.status, {**data, **changes})

    def test_capacity_fallback_keeps_the_schedule_and_the_memory_floor(self):
        class Pressure(Exception):
            pass

        def capacity(n):
            if n > 10:
                raise Pressure

        from unittest.mock import Mock
        workers = Mock(MemoryPressure=Pressure)
        workers.require_capacity.side_effect = capacity
        with patch.dict("sys.modules", {"academy_workers": workers}):
            trainer = train.Training(self.home, 12)
            trainer.pool_limit = train._pool_capacity(trainer.workers)
            self.assertEqual(trainer.pool_limit, 10)
            trainer.publish("learning")
            status = self.home / "match/status.json"
            self.assertEqual(json.loads(status.read_bytes())["simulationWorkerLimit"], 10)
            self.heartbeat()
            trainer.publish("learning")
            self.assertEqual(json.loads(status.read_bytes())["simulationWorkerLimit"], 9)
            self.assertEqual(len(train.practice_jobs(self.home, trainer.report, [()], trainer.workers, False)), 12)
            workers.require_capacity.side_effect = None
            self.assertEqual(train._pool_capacity(12), 12)
            workers.require_capacity.side_effect = Pressure
            with self.assertRaises(Pressure):
                train._pool_capacity(12)

    def test_dashboard_limit_only_applies_to_a_live_fresh_game(self):
        def report(workers=12):
            trainer = train.Training(self.home, workers)
            trainer.publish("learning")
            row = json.loads((self.home / "match/status.json").read_bytes())
            self.assertEqual(row["workers"], workers)
            return row["simulationWorkerLimit"]

        self.assertEqual(report(), 12)
        self.heartbeat()
        self.assertEqual(report(), 9)
        self.assertEqual(report(8), 8)
        self.heartbeat(generation=8700)
        self.assertEqual(report(), 9)
        with patch("match_train.psutil.pid_exists", return_value=False):
            self.assertEqual(report(), 12)
        now = datetime.now(timezone.utc)
        for bad in (dict(phase="waiting"), dict(phase="connected"), dict(phase="stopped"),
                    dict(pid=0), dict(version=True), dict(generation=False), dict(generation=-1),
                    dict(updatedAt=(now-timedelta(seconds=11)).isoformat()),
                    dict(updatedAt=(now+timedelta(seconds=10)).isoformat()), dict(updatedAt="invalid")):
            with self.subTest(bad=bad):
                self.heartbeat(**bad)
                self.assertEqual(report(), 12)
        self.status.write_text("{")
        self.assertEqual(report(), 12)

    def test_twelve_jobs_resume_in_place_and_nexto_never_enters_the_worker_pool(self):
        # Use the real spawn-context semaphore, with threads standing in for
        # heavy simulation processes so all twelve can be held at a barrier.
        slots = multiprocessing.get_context("spawn").BoundedSemaphore(train.LAN_WORKERS)
        self.heartbeat()
        jobs = train.practice_jobs(self.home, train.initial(), [("frozen",)], 12, False)
        jobs[3:3] = train.trial(self.home, (), "Nexto", 1, 3, 10, 1, 30)
        jobs.append((*jobs[3][:2], "Nexto delay 2", *jobs[3][3:]))
        started, waiting, parents = [], set(), []
        lock = Lock()
        nine, blocked, twelve, release = Event(), Event(), Event(), Event()
        playing = train._lan_playing

        def check(home):
            live = playing(home)
            with lock:
                waiting.add(get_ident())
                if len(waiting) == 3:
                    blocked.set()
            return live

        def simulate(*job):
            if train.match_opponents.is_nexto(job[2]):
                parents.append(get_ident())
            else:
                with lock:
                    started.append(job)
                    if len(started) == 9:
                        nine.set()
                    if len(started) == 12:
                        twelve.set()
                self.assertTrue(release.wait(10))
            return job

        def run(pool):
            return get_ident(), train.batch(pool, jobs)

        with patch.object(train, "_slots", slots), patch.object(train, "play", side_effect=simulate), \
                patch.object(train, "_lan_playing", side_effect=check), \
                ThreadPoolExecutor(12) as workers, ThreadPoolExecutor(1) as parent:
            outcome = parent.submit(run, workers)
            try:
                self.assertTrue(nine.wait(3))
                self.assertTrue(blocked.wait(3))
                self.assertEqual(len(started), 9)
                self.heartbeat(phase="connected")
                self.assertTrue(twelve.wait(3))
            finally:
                release.set()
            pid, results = outcome.result()
        self.assertEqual(parents, [pid]*3)
        self.assertEqual(results, jobs)

    def test_worker_error_does_not_lose_a_permit(self):
        slots = multiprocessing.get_context("spawn").BoundedSemaphore(1)
        self.heartbeat()
        with patch.object(train, "_slots", slots), patch.object(train, "play", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                train._simulate(self.home)
        self.assertTrue(slots.acquire(False))
        slots.release()
