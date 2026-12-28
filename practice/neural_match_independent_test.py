"""Durable isolation between the selector, control learner and held-out tests."""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from match_freedom import INPUTS, sample
from match_independent import Independent
from match_train import Training


class IndependentTraining(TestCase):
    def test_separate_training_control_and_matched_exams_resume_from_fixed_foundation(self):
        with TemporaryDirectory() as folder, patch("academy_workers.require_capacity"), \
                patch("match_skills.Skills") as skills, patch("neural_sparring.available", return_value=False):
            home = Path(folder)
            (home/"match").mkdir()
            skills.validate.return_value = dict(count=84, run=7, generation=500)
            t = Training(home, 12, cpu=True)
            t.open()
            t.report.update(generation=7000, stage=7)
            t.save()
            trainer = Training(home, 12, cpu=True)
            trainer.open()
            free = trainer.independent
            self.assertIsNotNone(free)
            original = free.reference[0].copy()
            self.assertFalse(free.reference[0].flags.writeable)
            with torch.no_grad():
                trainer.model[0].weight.add_(1.)
            # A tiny behavioral batch. No worker, live status, or real files.
            jobs = []
            def submit(reference, weights, mode, side, start, seed, seconds, training):
                self.assertIs(reference, free.reference)
                jobs.append((weights is not None, mode, side, start, seed, training))
                result = Future()
                counts = dict(games=1, draws=1, decisions=0)
                paths = []
                if training:
                    rng = np.random.default_rng(seed)
                    obs = np.zeros(INPUTS, np.float32)
                    path = [(sample(weights, obs, rng)[1], i*.01, i == 19) for i in range(20)]
                    paths.append(path)
                    counts["decisions"] = len(path)
                result.set_result(dict(counts=counts, paths=paths))
                return result
            free.learn(free.practice(submit, 7001))
            free.compare(submit, 7001)
            self.assertEqual(len(jobs), 14)
            self.assertEqual({j[1] for j in jobs[2:]}, {1, 2, 3})
            for a, b in zip(jobs[2::2], jobs[3::2], strict=True):
                self.assertTrue(a[0] and not b[0])
                self.assertEqual(a[1:], b[1:])
                self.assertFalse(a[-1])
                self.assertNotIn(a[4], {j[4] for j in jobs[:2]})
            self.assertEqual(free.report["totals"]["decisions"], 40)
            self.assertEqual(free.report["totals"]["games"], 2)
            self.assertEqual(free.report["benchmark"]["reference"]["games"], 6)
            self.assertEqual(trainer.report["totals"]["games"], 0)
            trainer.report["generation"] += 1
            trainer.save()
            resumed = Training(home, 12, cpu=True)
            resumed.open()
            other = resumed.independent
            self.assertEqual(other.report["foundationGeneration"], 7000)
            self.assertEqual(other.report["updates"], 1)
            np.testing.assert_array_equal(original, other.reference[0])
            self.assertFalse(np.array_equal(original, resumed.model[0].weight.detach().numpy()))
            for a, b in zip(other.learner.export(), free.learner.export(), strict=True):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                Independent(resumed.report, resumed.model)
