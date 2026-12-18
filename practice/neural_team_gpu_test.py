"""The accelerator proposes controls. Only independent paired checks admit them."""
from collections import Counter
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np
import torch

from neural_features import observe
from neural_team_gpu import (BATCH, ROOTS, STEPS, WORLDS, TeamSearch, eligible, metrics, noise,
                             select, simulate)
from simulation import Simulation


def starts():
    samples = []
    for size in (2, 3):
        sim = Simulation(42, size)
        for i in range(20):
            sim.reset(("attack", "midfield", "defend")[i % 3])
            for seat in range(size * 2):
                samples.append(np.tile(observe(sim.neural_frame(seat)), 2))
    rows = np.stack(samples)
    return rows[eligible(rows)]


class TeamGPUTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows = starts()

    def test_only_grounded_complete_teams(self):
        self.assertEqual(set(self.rows[:, 4]), {.5, 1.})
        rows = self.rows[:7].copy()
        rows[0, 3] = 1
        rows[1, 35] = 0
        rows[2, 55] = 1
        rows[3, 14] = .3
        rows[4, 95 + 18] = 0
        rows[5, 15] = np.nan
        self.assertEqual(eligible(rows).tolist(), [False]*6 + [True])

    def test_padded_cars_have_no_effect_but_opponents_change_outcome(self):
        x = torch.from_numpy(self.rows[self.rows[:, 4] == .5][:6].copy())
        variations = noise(len(x), 4, "cpu")
        with torch.inference_mode():
            before = simulate(x, variations)
            self.assertTrue(torch.isfinite(before).all())
            x[:, 57:75] = .4
            x[:, 114:132] = -.25
            torch.testing.assert_close(simulate(x, variations), before)
            x[:, 76:78] = x[:, 9:11] + .05
            self.assertGreater((simulate(x, variations) - before).abs().max().item(), .01)

    def test_no_credit_without_repeatable_advantage_and_rocket_verification(self):
        rows = self.rows[:6]
        scores = np.zeros((6, 6, 64))
        scores[0, 0, 0] = 10 # one lucky perturbation
        scores[1, 4] = .015
        scores[2, 1] = np.nan
        scores[3, 0] = .88
        scores[4, 4] = .7
        scores[5, 3] = .42
        checker = Mock()
        checker.verify.side_effect = [False, True, True]
        result = select(rows, scores, np.full(6, 2), checker)
        self.assertEqual(checker.verify.call_count, 3)
        np.testing.assert_array_equal(result[0], rows[4:])
        np.testing.assert_array_equal(result[1][:, [1, 6]], [[2, -1], [-1, 1]])
        self.assertTrue((result[1][:, [0, 2, 3, 4, 5, 7]] == -1).all())
        checker.verify.side_effect = [False] * 3
        self.assertIsNone(select(rows, scores, np.full(6, 2), checker))

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_actual_cuda_team_rollouts_match_cpu_and_refresh(self):
        batch = np.resize(self.rows, (ROOTS, self.rows.shape[1]))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(31)
            v = noise(20, WORLDS, "cpu")
        x = torch.from_numpy(batch[:20])
        with torch.inference_mode():
            cpu = simulate(x, v)
            gpu = simulate(x.cuda(), v.cuda()).cpu()
            torch.testing.assert_close(cpu, gpu, atol=.01, rtol=.01)
            search = TeamSearch()
            search.begin(batch)
            a = search.finish().copy()
            self.assertEqual(a.shape, (ROOTS, 6, WORLDS))
            self.assertEqual(a.size, BATCH)
            self.assertGreater(search.ms, 0.)
            search.begin(batch)
            b = search.finish()
            self.assertFalse(np.array_equal(a, b))
            self.assertTrue(np.isfinite(b).all())
        counts = Counter(team_worlds=BATCH, team_gpu_steps=BATCH*STEPS)
        self.assertEqual(metrics(counts, None)["steps"], BATCH*STEPS)
        self.assertFalse(metrics(counts, None)["active"])
