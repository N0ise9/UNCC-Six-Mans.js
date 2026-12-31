"""Ceiling launches require a real nose-down backflip and an accelerated ball."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction
from academy_musty import _preview
from academy_suite import curriculum
from academy_trick_aim import MustyAim, _timings
from tests.academy.neural_academy_approach_test import FINAL, untrained


KEY = "musty_ceiling"


class CeilingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fields = [a for _, a in starts(KEY, 7, 2026122752, 216)]

    def test_moving_pass_needs_speed_gain_even_when_aimed_forward_and_up(self):
        frame = _start(*self.fields[115])[0].neural_frame(0)
        # This strike travels forward at 904 uu/s and rises at 25 uu/s
        # but gains less than 380 uu/s over the incoming descending pass.
        self.assertIsNone(_preview(frame, False, 1, (8, 9, 3, .041499972343444824)))

    def test_mirror_dodge_and_approach_and_read_legacy_straight_flips(self):
        frame = _start(*self.fields[131])[0].neural_frame(0)
        bank = np.zeros((1, 18))
        bank[0, :8] = MustyAim.features(frame)
        bank[0, 0] *= -1
        bank[0, 8:13] = (8, 9, 3, -.06, .35)
        self.assertEqual(next(_timings(KEY, frame, bank)), [8, 9, 3, .06, -.35])
        self.assertEqual(next(_timings(KEY, frame, bank[:, :12])), [8, 9, 3, .06, 0.])

    def test_frozen_launch_timings_reach_high_crosses_without_teacher(self):
        guide = Instruction(7, 2., 3)
        demos = [guide.demonstrate(a) for _, a in starts(KEY, 7, 2026122751, 36)]
        student = untrained()
        skill = curriculum(KEY)
        student.musty_aim.fit(KEY, demos, skill, FINAL)
        fields = [self.fields[i] for i in (20, 99, 105, 115, 206, 131)]
        with patch("academy_musty.demonstrate", side_effect=AssertionError("Teacher in assessment")):
            rows = episodes_batch(fields, Decisions(student, fields))
        self.assertEqual(measures(skill, FINAL, rows)[0]["passed"], len(fields))
        actions = rows[-1]["actions"].copy()
        dodge = np.flatnonzero(actions[:, 5])[-1]
        self.assertEqual(actions[dodge, 2], 2.)
        self.assertNotEqual(actions[dodge, 3], 1.)
        actions[dodge, 3] = 1.
        idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
        it = iter(actions)
        straight = episode(*fields[-1], lambda _: next(it, idle)[None])
        self.assertFalse(straight["success"] and straight["error"] <= 2.)
