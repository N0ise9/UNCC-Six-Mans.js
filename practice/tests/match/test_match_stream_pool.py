"""Exercise process affinity, resume and clean shutdown with tiny streams."""
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from match_stream_pool import StreamPool


def synthetic(home, foundation, actor, size, side, exercise, seed, ticks):
    """Top-level fixture so Windows spawned workers use the same factory."""
    try:
        for i in range(ticks):
            if actor == "error":
                raise ValueError("invalid policy")
            if actor == "truncated":
                return
            actor = yield dict(seed=seed, actor=actor, tick=i, pid=os.getpid(),
                               torch="torch" in sys.modules, complete=i == ticks-1)
    finally:
        (home/str(seed)).touch()


class StreamPoolTests(TestCase):
    def setUp(self):
        self.context = multiprocessing.get_context("spawn")
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("match_free_play.stream", synthetic))

    def start(self, seed, rival="standard", ticks=2):
        return self.home, (), 2, 1, SimpleNamespace(rival=rival), seed, ticks

    def test_low_capacity_native_and_unfinished_cleanup(self):
        for n, expected in ((1, (1, 0)), (2, (1, 1)), (5, (1, 2)), (6, (2, 4)), (12, (2, 4))):
            with StreamPool(n, self.context, None) as pool:
                self.assertEqual((pool.lanes, pool.reserved), expected)
                self.assertLess(pool.reserved, n)
                for i in (-1, 2*pool.lanes):
                    with self.assertRaises(ValueError):
                        pool.submit(i, None, 0)
                native = self.start(100+n, "Nexto")
                self.assertEqual(pool.submit(0, native, 1).result()["pid"], os.getpid())
                self.assertTrue(pool.submit(0, None, 2).result()["complete"])
                self.assertTrue((self.home/str(100+n)).is_file())
                local = pool.submit(1, self.start(n), 1, native=n > 2).result()
                self.assertEqual(local["pid"], os.getpid())
                with self.assertRaises(RuntimeError):
                    pool.submit(1, self.start(n+5), 2)
            self.assertTrue((self.home/str(n)).is_file())
            with self.assertRaises(RuntimeError):
                pool.submit(0, None, 3)

    def test_worker_affinity_permit_and_failure_recovery(self):
        from datetime import datetime, timezone
        import json
        folder = self.home/"match"
        folder.mkdir()
        status = dict(version=1, pid=os.getpid(), phase="playing", generation=1,
                      updatedAt=datetime.now(timezone.utc).isoformat())
        (folder/"play-status.json").write_text(json.dumps(status))
        slots = self.context.BoundedSemaphore(1)
        with StreamPool(3, self.context, slots) as pool:
            slots.acquire()
            try:
                first = pool.submit(0, self.start(10), 101)
                with self.assertRaises(RuntimeError):
                    pool.submit(0, None, 102)
                self.assertFalse(first.done())
            finally:
                slots.release()
            a = first.result(timeout=15)
            self.assertFalse(a["torch"])
            self.assertNotEqual(a["pid"], os.getpid())
            self.assertEqual((a["actor"], a["tick"], a["complete"]), (101, 0, False))
            self.assertTrue(slots.acquire(False))
            slots.release()
            with self.assertRaises(RuntimeError):
                pool.submit(0, None, 102, native=True)
            with self.assertRaises(RuntimeError):
                pool.submit(0, self.start(11), 102)
            b = pool.submit(0, None, 102).result(timeout=10)
            self.assertEqual((b["pid"], b["actor"], b["tick"], b["complete"]), (a["pid"], 102, 1, True))
            with self.assertRaises(RuntimeError):
                pool.submit(0, None, 103)
            for i, (bad, kind) in enumerate((("error", ValueError), ("truncated", RuntimeError))):
                with self.assertRaises(kind):
                    pool.submit(0, self.start(12+i), bad).result(timeout=10)
                self.assertTrue(slots.acquire(False))
                slots.release()
            c = pool.submit(0, self.start(15), 104).result(timeout=10)
            d = pool.submit(1, self.start(16), 201).result(timeout=15)
            self.assertEqual(c["pid"], a["pid"])
            self.assertNotEqual(d["pid"], c["pid"])
        self.assertTrue(all((self.home/str(seed)).exists() for seed in (10, 12, 13, 15, 16)))


class LiveWindowTests(TestCase):
    def test_real_rocket_sim_state_and_critic_survive_spawned_windows(self):
        import numpy as np
        from match_exchange import Exercise
        from match_freedom import Direct, SHAPES

        def actor(value):
            arrays = tuple(np.zeros(s, np.float32) for s in SHAPES)
            arrays[-1][-1] = value
            return Direct(arrays)

        with StreamPool(2, multiprocessing.get_context("spawn"), None) as pool:
            start = (Path(), None, 1, 0, Exercise("kickoff", "regulation", "self", actor(0.)), 333, 48)
            first = pool.submit(0, start, actor(.5)).result(timeout=15)
            second = pool.submit(0, None, actor(.25)).result(timeout=15)
        self.assertEqual(first["regulation"]["ticks"], second["firstTick"])
        for part, v in ((first, .5), (second, .25)):
            self.assertFalse(part["complete"])
            self.assertEqual(part["counts"]["games"], 0)
            self.assertEqual(part["counts"]["decisions"], len(part["paths"][0]))
            self.assertEqual(part["paths"][0].next_value, v)
            self.assertTrue(all(data.output[-1] == v for data, _, _ in part["paths"][0]))
