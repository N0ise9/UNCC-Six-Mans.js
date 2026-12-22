"""Exercise trainer-side predictions with synthetic observations and a fresh policy."""
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np
import torch

from academy_inference import Accelerator, LANES, ROWS, Remote
from academy_mechanics import Player
from academy_model import Driver
from academy_workers import SimulationPool
from neural_features import INPUTS


def _run(actor, batches, fail):
    answers = []
    if fail:
        raise ValueError("Stopped a lane")
    with torch.inference_mode():
        for states in batches:
            if isinstance(actor, Remote):
                answers.append(actor.logits(states))
            else:
                answers.append(actor(torch.from_numpy(states)).numpy())
    return isinstance(actor, Remote), torch.cuda.is_initialized(), answers


def _broken_lane(actor, batches, fail):
    if fail:
        raise BrokenProcessPool("Interrupted lane")
    return _run(actor, batches, False)


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.actor = Player(Driver(precision=True)).eval().share_memory()
        rng = np.random.default_rng(352)
        self.jobs = [(self.actor, [rng.normal(size=(n, INPUTS)).astype(np.float32) for n in shapes], False)
                     for shapes in [(48, 4, 1), (16, 2)]]
        self.pool = SimulationPool(2)
        self.addCleanup(self.pool.close)

    def _threads(self):
        self.pool.lanes = [ThreadPoolExecutor(1) for _ in self.jobs]

    def _check(self, results):
        self.assertEqual(len(results), len(self.jobs))
        for (_, _, rows), job in zip(results, self.jobs):
            expected = _run(*job)[2]
            for actual, reference in zip(rows, expected, strict=True):
                np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-4)

    def test_cpu_only_keeps_the_worker_model(self):
        self._threads()
        with patch.object(torch.cuda, "is_available", return_value=False):
            service = Accelerator()
        rows = self.pool.wave(_run, self.jobs, inference=service)
        self._check(rows)
        self.assertFalse(any(remote for remote, _, _ in rows))
        self.assertEqual(service.calls, 0)

    def test_failed_lane_and_failed_service_are_bounded_to_the_wave(self):
        self._threads()
        service = Accelerator()
        service.enabled = True
        service.inputs = torch.empty((96, INPUTS))
        with patch.object(service, "_prepare"), patch.object(service, "_predict",
                side_effect=lambda actor, n, verify: actor(service.inputs[:n]).numpy()):
            failed = [(self.actor, [], True), self.jobs[1]]
            with self.assertRaisesRegex(ValueError, "Stopped a lane"):
                self.pool.wave(_run, failed, inference=service)
            self._check(self.pool.wave(_run, self.jobs, inference=service))
        with patch.object(service, "_prepare"), patch.object(service, "_predict",
                side_effect=RuntimeError("Failed CUDA verification")):
            self._check(self.pool.wave(_run, self.jobs, inference=service))
            self.assertFalse(service.enabled)
            self.assertEqual(service.reason, "Failed CUDA verification")
        self._check(self.pool.wave(_run, self.jobs, inference=service))

    def test_broken_pool_retries_with_new_channels_and_does_not_strand_other_lanes(self):
        service = Accelerator()
        service.enabled = True
        service.inputs = torch.empty((96, INPUTS))
        failed = [(self.actor, [], True), self.jobs[1]]
        with patch("academy_workers.ProcessPoolExecutor", side_effect=lambda *a, **k: ThreadPoolExecutor(1)), \
                patch.object(service, "_prepare"), patch.object(service, "_predict",
                side_effect=lambda actor, n, verify: actor(service.inputs[:n]).numpy()), redirect_stdout(StringIO()):
            with self.assertRaises(BrokenProcessPool):
                self.pool.wave(_broken_lane, failed, inference=service)
            self.assertEqual(self.pool.restarts, 1)
            self._check(self.pool.wave(_run, self.jobs, inference=service))

    def test_cuda_stays_in_trainer_and_reads_the_latest_weights_on_every_wave(self):
        service = Accelerator()
        if not service.enabled:
            self.skipTest(service.reason)
        for delta in (0., 1.):
            with torch.no_grad():
                self.actor.net[-1].bias.add_(delta)
            rows = self.pool.wave(_run, self.jobs, inference=service)
            self.assertTrue(service.enabled, service.reason)
            self.assertTrue(all(remote and not initialized for remote, initialized, _ in rows))
            self._check(rows)
        self.assertEqual(service.rows, 2*(48+4+1+16+2))
        # The final replay can be partially filled. No output from another
        # chunk or from a previous wave may appear in the returned rows.
        with torch.inference_mode():
            service.inputs.normal_()
            for count in (LANES*ROWS, LANES*ROWS-13, 1):
                values = service._predict(self.actor, count, verify=True)
                self.assertEqual(values.shape, (count, 8, 3))
