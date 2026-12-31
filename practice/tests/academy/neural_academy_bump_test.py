"""Validate the airborne bump, precision and subsequent goal in the real field."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_episode import episode, episodes_batch
from academy_decisions import Decisions
from academy_mechanics import Instruction
from academy_replay import Recording
from tests.academy.neural_academy_approach_test import FINAL, untrained
from academy_feedback import measures
from academy_suite import curriculum


class AirBumpTests(TestCase):
    def test_verified_carries_transfer_without_instructor_or_credit_for_shortcuts(self):
        key = "air_bump"
        skill, player = curriculum(key), untrained()
        guide = Instruction(7, 2., 3)
        demos = [guide.demonstrate(a) for _, a in starts(key, 1, 2026122821, 36)]
        learned = player.bump_aim
        for invalid in (dict(success=False), dict(error=2.1), dict(efficiency=.2)):
            learned.fit([dict(row, **invalid) for row in demos], skill, FINAL)
        self.assertEqual(int(learned.examples[0]), 0)
        learned.fit(demos, skill, FINAL)
        count = int(learned.examples[0])
        self.assertGreaterEqual(count, 24)
        learned.fit(demos, skill, FINAL)
        self.assertEqual(int(learned.examples[0]), count)

        args = [a for level in (1, 4, 7) for _, a in starts(key, level, 2026122822, 9)]
        recordings = {i: Recording(a[1]) for i, a in enumerate(args)}
        with patch("academy_bump.intercept", side_effect=AssertionError("Instructor used")), \
                patch("academy_episode._Proposal", side_effect=AssertionError("Assisted exam")):
            rows = episodes_batch(args, Decisions(player, args), recordings=recordings, diagnose=True)
        self.assertGreaterEqual(measures(skill, FINAL, rows)[0]["passed"], 26)
        for i, row in enumerate(rows):
            if not row["success"]:
                continue
            events = recordings[i].air_bump
            touches = events["touches"]
            self.assertGreaterEqual(len(touches), 2)
            self.assertGreaterEqual(touches[1]-touches[0], 5)
            self.assertLess(touches[-1], events["release"])
            self.assertLess(events["release"], events["bump"])
            self.assertTrue(events["scored"])
            self.assertTrue(all(v[0] == 2 for v in row["checks"].values()))

        # Revoke just the evidence that the keeper could stop the ball.
        # The same controls and collision cannot earn credit on an open net.
        i = next(i for i, row in enumerate(rows) if row["success"])
        replay = rows[i]["actions"]
        with patch("neural_bump.covered", return_value=False) as blocked:
            commands = iter(replay)
            self.assertFalse(episode(*args[i], lambda _: next(commands)[None])["success"])
            blocked.assert_called_once()

    def test_carry_bump_and_score_across_keeper_offsets(self):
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
            contacts = np.flatnonzero(row["states"][:, 8])
            self.assertGreaterEqual(len(contacts), 2)
            touch = contacts[0]
            self.assertFalse(row["states"][touch, 35])
            self.assertTrue(row["actions"][:touch, 5].any())
            self.assertFalse(row["actions"][-1, 6])
            commands = iter(row["actions"])
            with patch("academy_bump.intercept", side_effect=AssertionError("Instructor in assessment")):
                replay = episode(*arg, lambda x: next(commands)[None])
            self.assertTrue(replay["success"])
            self.assertAlmostEqual(row["error"], replay["error"])
            self.assertFalse(episode(*arg, lambda x: np.array([[2., 1., 1., 1., 1., 0., 1., 0.]]))["success"])
