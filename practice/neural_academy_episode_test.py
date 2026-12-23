"""Full mechanics catalog checks with the real Academy simulator."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import academy_episode as lessons
from neural_features import INPUTS, OBJECTIVES, WIDTH
from neural_watch import SKILLS


def idle(states):
    return np.tile([1, 1, 1, 1, 1, 0, 0, 0], (len(states), 1))


class EpisodeTests(unittest.TestCase):
    def test_stability_distinguishes_oscillation_from_noise_and_intentional_spin(self):
        def stability(before, after):
            def frame(turn, time):
                car = SimpleNamespace(pos=(0., 0., 0.), boost=0., angular=(turn, 0., 0.), demolished=False)
                return SimpleNamespace(me=car, time=time)
            motion = lessons._Motion()
            for _ in range(20):
                motion.observe(frame(before, 0.), frame(after, 1/15), lessons.Controls())
            return motion.quality()[1]
        self.assertEqual(stability(.08, -.08), 1.)
        self.assertEqual(stability(4., 5.), 1.)
        self.assertEqual(stability(3., -3.), 0.)

    def test_joint_motion_uses_weakest_role_for_each_requirement(self):
        with patch.object(lessons._Motion, "quality", side_effect=[(.3, 1.), (1., .4)]):
            result = lessons.episode("joint_pass", 2, 0, 0.)
        self.assertTrue(result["success"])
        self.assertEqual((result["efficiency"], result["stability"]), (.3, .4))

    def test_no_idle_completions_for_any_skill_or_implied_demonstrations(self):
        with patch.object(lessons, "_Proposal", side_effect=AssertionError("Instructor interference")):
            for i, skill in enumerate(SKILLS):
                size = 2 if skill == "joint_pass" else 1 + i % 3
                with self.subTest(skill=skill, size=size):
                    result = lessons.episode(skill, size, 2**96 + i, .5, idle)
                    self.assertFalse(result["success"])
                    self.assertEqual(result["progress"], 0.)
                    self.assertEqual(result["efficiency"], 0.)
                    self.assertTrue(np.isfinite(result["error"]) and result["error"] >= 0)
                    self.assertTrue(0 < result["seconds"] <= 8)
                    states = result["states"]
                    self.assertEqual(states.shape[1], INPUTS)
                    self.assertEqual(states.dtype, np.float32)
                    self.assertTrue(np.isfinite(states).all())
                    self.assertEqual(result["actions"].dtype, np.float32)
                    np.testing.assert_array_equal(result["actions"], idle(states))
                    np.testing.assert_array_equal(states[0, :WIDTH], states[0, WIDTH:])
                    self.assertTrue(np.all(states[0, list(OBJECTIVES[skill])] == 1.))

    def test_instructor_controls_replay_without_a_teacher(self):
        for skill, size, seed in (("ground", 1, 13), ("recovery", 1, 1), ("kickoff", 3, 0),
                                  ("car_control", 2, 42), ("speed_flip", 3, 0), ("air_dribble", 2, 0)):
            with self.subTest(skill=skill):
                demo = lessons.demonstration(skill, size, seed, 0.)
                self.assertIsNotNone(demo)
                states = demo["states"]
                np.testing.assert_array_equal(states[2:, WIDTH:], states[:-2, :WIDTH])
                commands = iter(demo["actions"])
                with patch.object(lessons, "_Proposal", side_effect=AssertionError("Instructor interference")):
                    reproduced = lessons.episode(skill, size, seed, 0., lambda x: [next(commands)])
                self.assertTrue(reproduced["success"])
                np.testing.assert_array_equal(reproduced["actions"], demo["actions"])
                self.assertEqual(reproduced["seconds"], demo["seconds"])
                self.assertEqual(reproduced["error"], demo["error"])
                self.assertEqual(reproduced["progress"], 1.)
                self.assertTrue(0 < reproduced["efficiency"] <= 1)
                self.assertTrue(0 < reproduced["stability"] <= 1)

    def test_fractional_ground_miss_does_not_gain_credit_from_rounding(self):
        # Rounding these inputs used to steer the instructor onto a successful line.
        args = ("ground", 1, 10, 0.)
        attempt = lessons.episode(*args)
        self.assertFalse(attempt["success"])
        self.assertTrue((attempt["actions"][:, :5] % 1 != 0).any())
        self.assertIsNone(lessons.demonstration(*args))
        rows = iter(attempt["actions"])
        replay = lessons.episode(*args, lambda _: [next(rows)])
        self.assertFalse(replay["success"])
        np.testing.assert_array_equal(replay["states"], attempt["states"])

    def test_joint_pass_requires_both_controllers_and_follow_through(self):
        for size in (2, 3):
            demo = lessons.demonstration("joint_pass", size, 0, 0.)
            self.assertIsNotNone(demo)
            for disabled in (None, "sender", "receiver"):
                actions = iter(demo["actions"].reshape(-1, size, 8))
                def play(states):
                    self.assertEqual(states.shape, (size, INPUTS))
                    result = next(actions, idle(states)).copy()
                    if disabled == "sender":
                        result[0] = idle(states)[0]
                    if disabled == "receiver":
                        receiver = np.flatnonzero(states[:, OBJECTIVES["receive_pass"][1]])
                        self.assertEqual(len(receiver), 1)
                        result[receiver] = idle(states)[receiver]
                    return result
                attempt = lessons.episode("joint_pass", size, 0, 0., play)
                self.assertEqual(attempt["success"], disabled is None)
                if disabled == "receiver":
                    self.assertTrue(0 < attempt["progress"] < 1.)

    def test_independent_starts_difficulty_and_failed_candidates(self):
        def straight(states):
            action = idle(states)
            action[:, 0] = 2
            action[:, 6] = 1
            return action

        result = lessons.episode("ground", 1, 10, 0., straight)
        self.assertFalse(result["success"])
        self.assertTrue(0 < result["progress"] < 1.)
        initial = result["states"][0]
        for seed, difficulty in ((10 + 2**32, 0.), (10, 1.)):
            other = lessons.episode("ground", 1, seed, difficulty, straight)
            self.assertFalse(np.array_equal(initial, other["states"][0]))
        self.assertIsNone(lessons.demonstration("ground", 1, 0, 0.))

    def test_reject_bad_controls_and_courses(self):
        for values in ([[1] * 7], [[1.5] * 8], [[-1] * 8], [[2] * 8], [[3] * 5 + [0] * 3]):
            with self.assertRaises(ValueError):
                lessons.episode("ground", 1, 9, .33, lambda x: values)
        for args in (("unknown", 1, 9, .1), ("joint_pass", 1, 9, .1),
                     ("wall", 4, 9, .1), ("ground", 2, -1, .2), ("ground", 2, 1, np.nan)):
            with self.assertRaises(ValueError):
                lessons.episode(*args, idle)
