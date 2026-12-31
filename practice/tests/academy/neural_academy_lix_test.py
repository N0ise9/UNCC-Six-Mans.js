"""A wall touch is insufficient without a native reset and controlled exit."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class LixJumpTests(TestCase):
    def test_wall_transition_reset_and_release_on_unseen_entries(self):
        key = "lix_jump"
        skill = curriculum(key)
        guide = Instruction(7, 2., 3)
        learner = untrained()
        demos = [guide.demonstrate(case) for _, case in starts(key, 7, 2026122917, 45)]
        heights = [round(float(r["states"][0, 21])*5200, 3) for r in demos]
        self.assertGreater(len(set(heights)), 35)
        self.assertGreater(max(heights)-min(heights), 5.)
        learner.trick_aim.fit(key, demos, skill, FINAL)
        self.assertGreaterEqual(int(learner.trick_aim.examples.sum()), 24)

        # Four entries near the end of the ramp previously made contact
        # with the wall but slid away without recovering the spent flip.
        entries = ((4, 5), (5, 8), (6, 2), (7, 7))
        cases = [list(starts(key, level, 2026122901, 9))[index][1] for level, index in entries]
        teachers = [guide.demonstrate(case) for case in cases]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")), \
             patch("academy_trick.demonstrate", side_effect=AssertionError("Assisted wall jump")):
            trials = episodes_batch(cases, Decisions(learner, cases), diagnose=True)

        for case, trial in zip(cases, trials, strict=True):
            actions = trial["actions"].copy()
            dodges = np.flatnonzero(actions[:, 5])
            self.assertEqual(len(dodges), 2)
            actions[dodges[-1], 5] = 0.
            commands = iter(actions)
            idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
            self.assertFalse(episode(*case, act=lambda _: next(commands, idle)[None])["success"])

        for (level, index), demo, trial in zip(entries, teachers, trials, strict=True):
            for name, row in (("instructor", demo), ("learner", trial)):
                with self.subTest(level=level, index=index, actor=name):
                    self.assertEqual(measures(skill, FINAL, [row])[0]["passed"], 1)
                    jumps = np.flatnonzero(row["actions"][:, 5])
                    self.assertEqual(len(jumps), 2)
                    # The native flip becomes available again after the dodge
                    # and before the car leaves the wall for the infield.
                    states = row["states"][jumps[-1]+1:]
                    recovered = (states[:, 6] > 0) & (np.abs(states[:, 19])*5200 > 3990)
                    self.assertTrue(np.any(recovered & (states[:, 21]*5200 < 1750)))
