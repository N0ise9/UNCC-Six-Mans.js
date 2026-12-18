import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import train
import workers
from policy import Model
from replay_prior import ReplayBook
from test_scenes import scene


class ParallelTrainingTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.training = self.home / "training.json"
        self.accepted = self.home / "validated.json"
        book = ReplayBook(self.home / "replays.json")
        self.enterContext(patch.multiple(train, HOME=self.home, TRAINING=self.training,
                                         PROMOTED=self.accepted, BATCH=self.home / "batch.json",
                                         ReplayBook=lambda: book, CHECKS=4, REFERENCE_PLAYS=4))
        self.enterContext(patch("builtins.print"))
        self.reports = []

        def save(path, row):
            if path == train.BATCH:
                self.reports.append(row)
            else:
                original(path, row)

        original = train.save_snapshot
        self.enterContext(patch.object(train, "save_snapshot", save))

    def test_full_parallel_cycle_counts_each_mode_and_reference_trial_once(self):
        (self.home / "replay-scenes.json").write_text(json.dumps({
            "version": 1, "modes": {str(s): [scene(s)] for s in train.SIZES}}))
        base = Model(skills={"read/old": [2, -6, 18, 1, -4, 16]})
        base.save(self.training)
        train.train(48, 21, workers=3, background=True)
        saved = Model.load(self.training)
        self.assertEqual(saved.counts["drills"], 48)
        self.assertEqual(saved.skills["read/old"], base.skills["read/old"])
        self.assertGreater(len(saved.skills), 1)
        self.assertEqual(set(saved.simulation_modes()), {"1", "2", "3"})
        for row in saved.by_mode.values():
            self.assertEqual(row["drills"], 16)
            self.assertGreater(row["updates"], 0)
        self.assertFalse(train.BATCH.exists())
        for name, total in [("training", 48), ("evaluating", 24), ("benchmarking", 24)]:
            rows = [r for r in self.reports if r["phase"] == name]
            self.assertEqual(rows[0]["activeSizes"], [1, 2, 3])
            self.assertEqual(rows[-1]["activeSizes"], [])
            self.assertEqual(rows[-1]["completed"], total)
            self.assertEqual(rows[-1]["replayDrills"], 24)
            self.assertEqual(rows[-1]["proDrills"], 8)
            self.assertTrue(all(r["pid"] == os.getpid() and r["total"] == total for r in rows))
            self.assertTrue(all(a["completed"] < b["completed"] for a, b in zip(rows, rows[1:])))
        history = json.loads((self.home / "generations.json").read_bytes())["rows"]
        self.assertEqual(len(history), 1)
        self.assertGreater(history[0]["elapsedMs"], 0)
        for mode in history[0]["by_mode"].values():
            self.assertEqual([mode[label]["drills"] for label in ("current", "next")], [4, 4])

    def test_stop_drains_completed_checkpoints_and_preserves_live_policy(self):
        Model().save(self.accepted)
        original = self.accepted.read_bytes()
        stop = self.home / "replays.stop"
        real = train.save_snapshot

        def pause(path, row):
            real(path, row)
            if path == train.BATCH and row["completed"]:
                stop.touch()

        with patch.object(train, "save_snapshot", pause):
            train.train(240, 88, workers=3, stop=stop)
        saved = Model.load(self.training)
        self.assertGreaterEqual(saved.counts["drills"], 10)
        self.assertLess(saved.counts["drills"], 240)
        self.assertEqual(saved.counts["drills"], self.reports[-1]["completed"])
        self.assertEqual(self.accepted.read_bytes(), original)
        self.assertFalse(train.BATCH.exists())
        self.assertFalse((self.home / "evaluation.json").exists())
        self.assertFalse((self.home / "generations.json").exists())

    def test_out_of_order_progress_cannot_duplicate_measurements(self):
        base = {"read/0": [3, -15, 75, 0, 0, 0]}
        increments = [{"read/0": [2, 8, 32, 1, -3, 9]}, {"read/0": [1, -4, 16, 1, -1, 1]}]
        self.assertEqual(train.pooled_skills(base, increments)["read/0"], [6, -11, 123, 2, -4, 10])
        self.assertEqual(base["read/0"][0], 3)
        phase = train.Phase("evaluating", {1: 40}, None, workers.Workers(2))
        for key, done in [("timing", 10), ("before", 20), ("before", 10), ("timing", 20), ("timing", 20)]:
            phase.progress((1, key), done, None)
        self.assertEqual([r["completed"] for r in self.reports], [0, 10, 30, 40])

    def test_policy_parallelism_keeps_physical_core_headroom(self):
        for cpus, expected in [(1, 1), (4, 2), (8, 4), (32, 4)]:
            with patch("workers.psutil.cpu_count", return_value=cpus), patch("workers.psutil.WINDOWS", False):
                self.assertEqual(workers.worker_limit(), expected)
        with self.assertRaises(ValueError):
            with workers.pool(0):
                self.fail("Invalid process count")

    def test_background_teacher_only_yields_to_a_running_neural_trainer(self):
        path = self.home / "status.json"
        report = {"phase": "learning", "updated": 99000, "pid": 123}
        with patch("workers.psutil.cpu_count", return_value=8), patch("workers.psutil.WINDOWS", False), \
                patch("workers.time", return_value=100), patch("workers.psutil.pid_exists", return_value=True) as alive:
            self.assertEqual(workers.worker_limit(path), 4)
            path.write_bytes(b"invalid")
            self.assertEqual(workers.worker_limit(path), 4)
            for change in ({"phase": "paused"}, {"phase": "error"}, {"updated": 69999}, {"pid": False}):
                path.write_text(json.dumps(report | change))
                self.assertEqual(workers.worker_limit(path), 4)
            for phase in ("warming", "learning"):
                path.write_text(json.dumps(report | {"phase": phase}))
                self.assertEqual(workers.worker_limit(path), 1)
                self.assertEqual(workers.worker_limit(), 4)
            alive.return_value = False
            self.assertEqual(workers.worker_limit(path), 4)
