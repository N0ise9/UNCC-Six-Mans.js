"""Exercise Academy safeguards with simulated pressure, never by exhausting RAM."""
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

import academy_mechanics as mechanics
import academy_train as driving
import academy_workers as workers
from academy_model import Driver
from academy_workers import GIB, MemoryPressure, SimulationPool


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "enabled").touch()

    def trainer(self, count=workers.DEFAULT_WORKERS):
        trainer = mechanics.Mechanics(self.folder, 123, Driver(precision=True), 83, workers=count)
        self.addCleanup(trainer.pool.close)
        return trainer

    def test_memory_headroom_limits_and_startup_reservation(self):
        with patch.object(workers, "_private", return_value=2 * GIB) as private, \
                patch.object(workers, "_available") as available:
            for ram, commit in [(2, 40), (32, 7), (14, 40), (32, 31)]:
                available.return_value = ram * GIB, commit * GIB
                with self.assertRaises(MemoryPressure):
                    workers.require_capacity(workers.DEFAULT_WORKERS)
                if ram >= 3 and commit >= 8:
                    workers.require_capacity()
                else:
                    with self.assertRaises(MemoryPressure):
                        workers.require_capacity()
            available.return_value = 15 * GIB, 32 * GIB
            workers.require_capacity(workers.DEFAULT_WORKERS)
            private.return_value = 8 * GIB
            with self.assertRaises(MemoryPressure):
                workers.require_capacity()

    def test_recycle_joins_old_pool_and_stops_on_repeated_growth(self):
        pool = SimulationPool(2)
        self.addCleanup(pool.close)
        lanes = [Mock() for _ in range(4)]
        for i, lane in enumerate(lanes):
            lane.submit.return_value.result.return_value = ((3 if i % 2 else 1) * GIB, i)
        with patch.object(workers, "ProcessPoolExecutor", side_effect=lanes) as create, \
                redirect_stdout(StringIO()):
            jobs = [(0,), (1,)]
            self.assertEqual(pool.wave(int, jobs), [0, 1])
            self.assertEqual(create.call_count, 2)
            self.assertEqual(pool.snapshot()["workerMiB"], 0)
            for lane in lanes[:2]:
                lane.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
            with self.assertRaises(MemoryPressure):
                pool.wave(int, jobs)
            self.assertEqual(create.call_count, 4)
            self.assertEqual(pool.restarts, 1)
            self.assertFalse(pool.lanes)

    def test_league_limit_scales_with_physical_ram_and_preserves_external_reserves(self):
        limit = workers.league_trainer_limit
        self.addCleanup(limit.cache_clear)
        with patch.object(workers.psutil, "virtual_memory") as memory, \
                patch.object(workers, "_private", return_value=9*GIB) as private, \
                patch.object(workers, "_available", return_value=(30*GIB, 33*GIB)) as available:
            for installed, cap in ((16, 8), (36, 12), (61, 16), (128, 16)):
                memory.return_value.total = installed*GIB
                limit.cache_clear()
                self.assertEqual(limit(), cap*GIB)
            workers.league_capacity(12)
            with self.assertRaisesRegex(MemoryPressure, "8 GiB"):
                workers.require_capacity()
            pool = SimulationPool(2, capacity_check=workers.league_capacity)
            pool.lanes = [Mock()]
            pool.open_lanes(1)
            self.assertEqual(workers.league_memory(), dict(privateMiB=9216, limitMiB=16384,
                                                          freeMiB=30720, commitFreeMiB=33792))
            for ram, commit in ((2, 40), (32, 7), (3, 9)):
                available.return_value = ram*GIB, commit*GIB
                with self.assertRaises(MemoryPressure):
                    pool.open_lanes(2)
            available.return_value = 32*GIB, None
            self.assertIsNone(workers.league_memory()["commitFreeMiB"])
            private.return_value = 16*GIB
            with self.assertRaisesRegex(MemoryPressure, "16 GiB"):
                pool.open_lanes(1)

    def test_recovery_discards_partial_results_and_preserves_order(self):
        pool = SimulationPool(2)
        self.addCleanup(pool.close)
        lanes = [Mock() for _ in range(4)]
        for i, lane in enumerate(lanes):
            lane.submit.return_value.result.return_value = (GIB, i)
        lanes[1].submit.return_value.result.side_effect = BrokenProcessPool()
        with patch.object(workers, "ProcessPoolExecutor", side_effect=lanes), redirect_stdout(StringIO()):
            self.assertEqual(pool.wave(int, [(0,), (1,)]), [2, 3])
            self.assertEqual(pool.snapshot()["workerMiB"], 2048)
            self.assertEqual(pool.snapshot()["largestWorkerMiB"], 1024)
            self.assertEqual(pool.restarts, 1)

    def test_low_memory_pauses_both_trainers_without_overwriting_progress(self):
        trainer = self.trainer()
        trainer.begin("car_control")
        saved = trainer.path.read_bytes()
        for engine in (driving.Academy(self.folder), trainer):
            with patch.object(workers, "_available", return_value=(24 * GIB, GIB)), \
                    patch.object(workers, "ProcessPoolExecutor") as create, redirect_stdout(StringIO()):
                engine.run(watch=True)
                create.assert_not_called()
            flag = self.folder / "paused"
            self.assertTrue(flag.is_file())
            report = json.loads((self.folder / "status.json").read_bytes())
            self.assertEqual((report["phase"], report["pauseReason"]), ("paused", "memory"))
            self.assertEqual(trainer.path.read_bytes(), saved)
            flag.unlink()
            engine.publish("learning")
            self.assertNotIn("pauseReason", json.loads((self.folder / "status.json").read_bytes()))

    def test_mechanics_split_all_practice_and_test_cases_across_twelve_in_order(self):
        trainer = self.trainer()
        self.assertEqual(trainer.pool.workers, 12)
        def inspect(function, jobs):
            self.assertEqual(len(jobs), 12)
            sizes = [len(group) for _, group, _ in jobs]
            self.assertLessEqual(max(sizes), 4 if jobs[0][2] else mechanics.EVALUATION_ARENAS)
            self.assertLessEqual(max(sizes) - min(sizes), 1)
            if jobs[0][2]:
                self.assertEqual(sizes, [2] * 12)
            return [group for _, group, _ in jobs]
        with patch.object(trainer.pool, "wave", side_effect=inspect):
            for count in (mechanics.PRACTICE, mechanics.DEVELOPMENT, mechanics.EXAM):
                starts = list(mechanics.cases("car_control", 45, count, 7, None))
                rows = trainer.simulate(None, starts, practice=count == mechanics.PRACTICE)
                self.assertEqual(list(rows), starts)
        self.assertEqual((trainer.pool.practice, trainer.pool.evaluation), (12, 12))

    def test_single_generation_uses_twelve_real_processes_and_matches_serial_results(self):
        # The real 12-worker integration test needs 32 GiB of free Windows
        # commit before launch. Keep the production reserve in force.
        try:
            workers.require_capacity(12)
        except MemoryPressure as exc:
            self.skipTest(f"Twelve-worker integration test requires more headroom: {exc}")
        self.check_generation(12)

    def test_two_real_workers_match_serial_results(self):
        self.check_generation(2)

    def check_generation(self, count):
        trainer = self.trainer(count)
        pool = trainer.pool
        ids = pool.wave(os.getpid, [()] * count)
        self.assertEqual(len(set(ids)), count)
        self.assertNotIn(os.getpid(), ids)
        actor = trainer.model.cpu().eval()
        cases = list(mechanics.cases("car_control", 68, 24, 1, None))
        guide = mechanics.Instruction(1, 30., 2)
        parallel = list(trainer.simulate(actor, cases, practice=guide))
        self.assertEqual(len(parallel), len(cases))
        for actual, expected in zip(parallel, mechanics._simulate(actor, cases, guide)):
            for attempt, reference in zip(actual, expected):
                for key in reference:
                    np.testing.assert_array_equal(attempt[key], reference[key])
        self.assertEqual(pool.wave(os.getpid, [()] * count), ids)
        with patch.object(mechanics, "DEVELOPMENT", 24):
            trainer.run(watch=False)
        self.assertFalse(pool.lanes)
        report = json.loads((self.folder / "status.json").read_bytes())
        self.assertEqual((report["phase"], report["generation"]), ("paused", 84))
        self.assertEqual(report["resources"]["practiceWorkers"], count)
        self.assertEqual(report["resources"]["evaluationWorkers"], count)
