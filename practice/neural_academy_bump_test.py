"""Validate the airborne bump, precision and subsequent goal in the real field."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_episode import episode
from academy_feedback import measures
from academy_suite import curriculum


class AirBumpTests(TestCase):
    def test_shoot_bump_and_score_across_keeper_offsets(self):
        key = "air_bump"
        args = [a for level in (1, 4, 7) for _, a in starts(key, level, 659713, 9)]
        rows = [episode(*a) for a in args]
        report = measures(curriculum(key), dict(level=7, practiceRadius=2.), rows)[0]
        self.assertGreaterEqual(report["passed"], len(rows)-2, report)
        self.assertGreater(len(set(round(float(r["actions"][0, 1]), 3) for r in rows)), 6)
        # Replaying the exact inputs in a fresh stadium must reproduce the
        # airborne contact, keeper displacement and live goal without a preview.
        for size in (1, 2, 3):
            arg, row = next((a, r) for a, r in zip(args, rows) if a[1] == size and r["success"])
            touch = np.flatnonzero(row["states"][:, 8])[0]
            self.assertFalse(row["states"][touch, 35])
            self.assertTrue(row["actions"][:touch, 5].any())
            self.assertFalse(row["actions"][-1, 6])
            commands = iter(row["actions"])
            with patch("academy_bump.intercept", side_effect=AssertionError("Instructor in assessment")):
                replay = episode(*arg, lambda x: next(commands)[None])
            self.assertTrue(replay["success"])
            self.assertAlmostEqual(row["error"], replay["error"])
            self.assertFalse(episode(*arg, lambda x: np.array([[2., 1., 1., 1., 1., 0., 1., 0.]]))["success"])
