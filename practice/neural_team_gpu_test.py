"""The accelerator proposes controls. Only independent paired checks admit them."""
from collections import Counter
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np
import torch

from neural_features import observe
from neural_team_gpu import (BATCH, ROOTS, STEPS, WORLDS, TeamSearch, _rank, eligible, metrics, noise,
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


def reference_rank(scores, baseline):
    """Independent NumPy implementation of the paired advantage criteria."""
    gain = scores - scores[np.arange(len(scores)), baseline, None, :]
    robust = .65 * gain.mean(-1) + .35 * np.quantile(gain, .25, axis=-1)
    robust[(gain > .01).mean(-1) < .62] = -np.inf
    robust[~np.isfinite(scores).all(axis=(1, 2))] = -np.inf
    return np.stack((robust.max(-1), robust.argmax(-1)), axis=1)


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

    def test_rank_matches_paired_quantile_and_rejects_unreliable_worlds(self):
        rng = np.random.default_rng(15)
        scores = rng.normal(size=(ROOTS, 6, WORLDS)).astype(np.float32)
        baseline = rng.integers(0, 6, ROOTS)
        scores += rng.normal(size=(ROOTS, 6, 1))
        scores[:4], baseline[:4] = 0., 2
        scores[0, 3, :39] = 1.
        scores[1, 3, :40] = 1.
        scores[2, 0, 0] = np.nan
        scores[2, 1] = 1.
        scores[3, 4:] = np.arange(1, WORLDS + 1)
        expected = reference_rank(scores, baseline)
        self.assertTrue(np.isneginf(expected[[0, 2], 0]).all())
        self.assertEqual(expected[[1, 3], 1].tolist(), [3, 4])
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            actual = _rank(torch.from_numpy(scores).to(device), torch.from_numpy(baseline).to(device))
            np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=1e-6, rtol=1e-5)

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
            for baseline in (np.arange(ROOTS) % 6, np.full(ROOTS, 3)):
                search.begin(batch, baseline)
                ranked = search.finish()
                self.assertEqual(ranked.shape, (ROOTS, 2))
                expected = reference_rank(search.scores.cpu().numpy(), baseline)
                np.testing.assert_allclose(ranked, expected, atol=1e-6, rtol=1e-5)
        counts = Counter(team_worlds=BATCH, team_gpu_steps=BATCH*STEPS)
        self.assertEqual(metrics(counts, None)["steps"], BATCH*STEPS)
        self.assertFalse(metrics(counts, None)["active"])
