"""Solo rebounds and team passes require a real controlled second contact."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, controls
from academy_replay import Recording, frames
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class PassingTests(TestCase):
    def test_freeze_distinct_practice_for_banks_and_receivers(self):
        skill = curriculum("pass_play")
        guide = Instruction(7, 2., 1)
        player = untrained()
        model = player.pass_aim
        cases = [arg for _, arg in starts("pass_play", 4, 721567, 54)]
        demos = [guide.demonstrate(arg) for arg in cases if arg[1] > 1]
        model.fit([dict(row, success=False) for row in demos], skill, FINAL)
        model.fit([dict(row, error=3.) for row in demos], skill, dict(level=1, practiceRadius=55.))
        self.assertEqual(model.examples.tolist(), [0, 0])
        model.fit(demos+demos, skill, FINAL)
        self.assertEqual(int(model.examples[0]), 0)
        self.assertGreaterEqual(int(model.examples[1]), 24)
        self.assertLessEqual(int(model.examples[1]), len(demos))
        args = [a for level in (1, 7) for _, a in starts("pass_play", level, 93143, 18) if a[1] > 1]
        clips = {i: Recording(a[1]) for i, a in enumerate(args)}
        saved = {k: v.clone() for k, v in model.state_dict().items()}
        with patch("academy_passing.demonstrate", side_effect=AssertionError("Used instructor")):
            rows = episodes_batch(args, Decisions(player, args), recordings=clips)
            single = episode(*args[0], controls(player))
        np.testing.assert_array_equal(single["actions"], rows[0]["actions"])
        self.assertGreaterEqual(measures(skill, FINAL, rows)[0]["passed"], 21)
        for key, buf in model.state_dict().items():
            self.assertTrue(torch.equal(buf, saved[key]))
        for i, row in enumerate(rows):
            release = np.flatnonzero(row["states"][:, 8])
            if len(release):
                self.assertFalse(row["actions"][release[0]:, 6].any())
            if row["success"]:
                self.assertEqual(len(release), 1)
                replay = frames(clips[i].finished())
                reception = next(j for j, f in enumerate(replay) if f[3][8])
                self.assertGreater(reception - release[0], 3)
                self.assertEqual(len(replay)-1-reception, 4)
                # The replay rounds both physical coordinates to 0.1 uu.
                self.assertGreaterEqual(replay[-1][0][1]-replay[reception][0][1], 79.9)

    def test_solo_must_actually_chase_the_bank(self):
        args = [a for _, a in starts("pass_play", 1, 2026122401, 9) if a[1] == 1]
        row = next((a, r) for a in args if (r := episode(*a))["success"])
        arg, demo = row
        self.assertIsNone(_start(*arg)[1].task.collector)
        first = np.flatnonzero(demo["states"][:, 8])[0]
        inputs = iter(demo["actions"][:first])

        def no_follow(states):
            return np.array([next(inputs, [1., 1., 1., 1., 1., 0., 0., 0.])], np.float32)

        self.assertFalse(episode(*arg, no_follow)["success"])
