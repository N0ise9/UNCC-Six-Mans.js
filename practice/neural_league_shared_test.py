"""Frozen assessment weights across spawn, retries and private seat histories."""
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.reduction import ForkingPickler
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from academy_workers import SimulationPool
from league_large import Policy as Model
from league_large_cpu import Policy
from league_workers import Round, _shared_driver
from match_free_play import Adapter
from match_freedom import Direct, INPUTS


def _probe(driver, x, history):
    global _held
    _held = driver.design.w["input.bias"]
    return _held.flags.writeable, driver.design.trace(x, history)


def _read_held():
    return float(_held[0])


class SharedAssessment(TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(923)
            cls.driver = Direct((), precision=True, design=Policy(Model().export()))

    def test_only_the_frozen_weights_are_shared(self):
        driver = _shared_driver(self.driver)
        data = ForkingPickler.dumps(driver)
        restored = ForkingPickler.loads(data)
        self.assertLess(len(data), 65536)
        for k, layer in restored.design.w.items():
            self.assertFalse(layer.flags.writeable)
            self.assertEqual(layer.tobytes(), self.driver.design.w[k].tobytes())
            self.assertTrue(np.shares_memory(driver.design.w[k], layer))
            self.assertFalse(np.shares_memory(self.driver.design.w[k], layer))
        first, second = Adapter(restored, None), Adapter(restored, None)
        first.weights.motion_history.fill(1.)
        self.assertFalse(second.weights.motion_history.any())
        self.assertIsNone(self.driver.motion_history)

    def test_spawned_lanes_use_the_same_pages_and_identical_math(self):
        pool = SimulationPool(2, capacity_check=lambda count: None)
        self.addCleanup(pool.close)
        pool.open_lanes(2)
        rng = np.random.default_rng(81)
        x = rng.standard_normal(INPUTS, dtype=np.float32)
        history = rng.standard_normal(self.driver.design.history_shape, dtype=np.float32)
        expected = self.driver.design.trace(x, history)
        shared = _shared_driver(self.driver)
        futures = [pool.submit_slice(i, _probe, (shared, x, history)) for i in range(2)]
        for future in futures:
            writable, actual = future.result(timeout=60)[1]
            self.assertFalse(writable)
            for a, b in zip(actual, expected, strict=True):
                self.assertEqual(a.tobytes(), b.tobytes())
        # No games are running. Change a sentinel in this test-only allocation
        # and read the views already held by both lanes, without resending it.
        weights = shared.design.w
        start = next(start for k, start, *_ in weights.layout if k == "input.bias")
        weights.storage[start] = 17.
        self.assertNotEqual(self.driver.design.w["input.bias"][0], 17.)
        for i in range(2):
            self.assertEqual(pool.submit_slice(i, _read_held, ()).result(timeout=15)[1], 17.)

    def test_allocation_failure_uses_original_drivers_and_preserves_scores(self):
        original = (self.driver, self.driver)
        trial = Round(Mock(), 2, [1, 2, 3], {1: (1, 0)}, None, None, 7, original)
        with patch("league_workers._SharedWeights", side_effect=OSError("no mapping")), \
                patch.object(trial, "_play", side_effect=lambda: self.assertIs(trial.drivers, original)) as play:
            trial.run()
        play.assert_called_once()
        self.assertEqual(trial.remaining, {0, 2})

    def test_worker_failure_retries_only_remaining_draws_with_private_weights(self):
        original = (self.driver, None)
        trial = Round(Mock(restarts=0), 2, [1, 2, 3], {}, None, None, 7, original)

        def play():
            if not trial.pool.restarts:
                self.assertIsNone(trial.drivers[1])
                self.assertTrue(trial.drivers[0].design.w.storage.is_shared())
                trial.remaining.remove(2)
                raise BrokenProcessPool("worker exited")
            self.assertIs(trial.drivers, original)
            self.assertEqual(trial.remaining, {0, 1})

        with patch("league_workers.league_capacity"), patch.object(trial, "_play", side_effect=play):
            trial.run()
        self.assertEqual(trial.pool.restarts, 1)
        self.assertIs(trial.drivers, original)

    def test_single_lane_and_older_drivers_keep_their_existing_path(self):
        legacy = Direct(())
        self.assertIs(_shared_driver(legacy), legacy)
        original = (self.driver, legacy)
        for workers, jobs in ((1, [1, 2]), (2, [1])):
            trial = Round(Mock(), workers, jobs, {}, None, None, 7, original)
            with patch.object(trial, "_play", side_effect=lambda: self.assertIs(trial.drivers, original)):
                trial.run()
