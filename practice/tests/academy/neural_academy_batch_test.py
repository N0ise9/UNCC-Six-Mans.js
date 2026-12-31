"""Batched decisions must preserve physics, role order and episode scores."""
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_decisions import Decisions, predict
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import controls
from academy_replay import Recording, frames
from academy_suite import curriculum
from arena import Controls
from neural_features import INPUTS, V3_WIDTH
from simulation import Simulation


class BatchTests(TestCase):
    def assert_same(self, actual, expected):
        # Recorded commands must reproduce every measurement. A replay
        # cannot provide the instructor's private catch parameters.
        if "joint" in expected:
            self.assertNotIn("joint", actual)
            self.assertEqual(len(expected["joint"]), 3)
            expected = {k: v for k, v in expected.items() if k != "joint"}
        self.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            if key in ("states", "actions"):
                np.testing.assert_array_equal(actual[key], expected[key], strict=True)
            else:
                self.assertEqual(actual[key], expected[key], key)

    def test_recall_preserves_shrinking_batches_and_uses_the_same_policy_for_both_roles(self):
        import academy_recall
        from tests.academy.neural_academy_approach_test import untrained

        active, saved = untrained(), untrained()
        with torch.no_grad():
            saved.prior[0, 0] = 4.
            saved.prior[1, 2] = 5.
        active.certificates = dict(joint_pass=object(), car_control=object())
        self.assertIsNone(academy_recall.objective(np.zeros(INPUTS)))
        args = [("joint_pass", 3, 654, .9), ("car_control", 1, 659, .4),
                ("air_control", 2, 621, .8), ("joint_pass", 2, 772, .5)]
        calls = []

        def select(actor, key):
            if getattr(actor, "certificates", {}).get(key):
                calls.append(key)
                return saved
            return actor

        with patch("academy_recall.select", side_effect=select):
            batch = episodes_batch(args, Decisions(active, args))
            self.assertEqual(set(calls), {"joint_pass", "car_control"})
            for a, row in zip(args, batch):
                expected = episode(*a, controls(saved if a[0] in active.certificates else active))
                self.assert_same(row, expected)
                self.assert_same(episode(*a, controls(active)), expected)

    def test_every_instructor_axis_reaches_simulation_history_and_replay(self):
        command = Controls(throttle=.75, steer=-.375, pitch=.125, yaw=.5, roll=-.625, boost=True)
        axes = np.array([.75, -.375, .125, .5, -.625], dtype=np.float32)
        step = Simulation.step_neural
        for skill in ("car_control", "speed", "aerial", "recovery", "joint_pass"):
            with self.subTest(skill=skill):
                roles = 2 if skill == "joint_pass" else 1
                args = (skill, roles, 42, .3)
                applied = []
                def capture(sim, *commands, **options):
                    applied.extend(commands[::2])
                    return step(sim, *commands, **options)
                with patch.object(Simulation, "step_neural", capture), patch(
                        "academy_episode._Proposal.command", return_value=command):
                    demo = episode(*args)
                self.assertGreater(len(applied), 2*roles)
                self.assertEqual(applied, [command]*len(applied))
                self.assertEqual(demo["actions"].dtype, np.float32)
                np.testing.assert_array_equal(demo["actions"][:, :5], np.tile(axes+1, (len(applied), 1)))
                np.testing.assert_array_equal(demo["states"][roles:, V3_WIDTH:V3_WIDTH+5],
                                              np.tile(axes, (len(applied)-roles, 1)))
                replay = iter(demo["actions"].reshape(-1, roles, 8))
                recording = Recording(roles)
                with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor interference")):
                    repeated, = episodes_batch([args], lambda *_: next(replay), recordings={0: recording})
                self.assert_same(repeated, demo)
                expected = [*axes, 0, 1, 0]
                self.assertEqual([frame[-1] for frame in frames(recording.finished())[1:]],
                                 [expected]*(len(applied)//roles))

    def test_mixed_batch_preserves_all_five_axes_for_every_learning_car(self):
        args = [("joint_pass", 2, 9, .2), ("car_control", 1, 7, .1), ("speed", 1, 6, .4)]
        def actions(states, indices):
            return np.tile(np.array([1.75, .625, .25, 1.5, 1.125, 0, 0, 0], np.float32), (len(states), 1))
        rows = episodes_batch(args, actions)
        for i, row in enumerate(rows):
            self.assertEqual(row["actions"].dtype, np.float32)
            np.testing.assert_array_equal(row["actions"][:, :5], np.tile([1.75, .625, .25, 1.5, 1.125], (len(row["actions"]), 1)))
            self.assert_same(row, episode(*args[i], lambda x: actions(x, [i])))
        for slot in (0, 1, 3):
            invalid = np.ones((4, 8), np.float32)
            invalid[slot, 5] = .5
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                episodes_batch(args, lambda *_: invalid)

    def test_reject_fractional_buttons_and_invalid_analog_controls(self):
        bad = [(i, .25) for i in range(5, 8)]
        bad.extend((i, value) for i in range(5) for value in (-.001, 2.001, np.nan, np.inf, -np.inf))
        for channel, value in bad:
            invalid = np.ones((1, 8), np.float32)
            invalid[0, channel] = value
            with self.subTest(channel=channel, value=value), self.assertRaises(ValueError):
                episode("car_control", 1, 3, .2, lambda *_: invalid)

    def test_replay_with_different_finish_times_and_joint_roles(self):
        args = [("joint_pass", 2, 0, 0.), ("car_control", 2, 42, 0.),
                ("joint_pass", 3, 0, 0.), ("kickoff", 3, 2, 0.), ("air_dribble", 2, 0, 0.)]
        demos = [episode(*a) for a in args]
        self.assertTrue(all(r["success"] for r in demos))
        roles = [2, 1, 3, 1, 1]
        durations = [len(r["actions"]) // n for r, n in zip(demos, roles)]
        calls = []

        def replay(states, indices):
            tick = len(calls)
            self.assertEqual(indices, [i for i, end in enumerate(durations) if tick < end])
            self.assertEqual(states.shape, (sum(roles[i] for i in indices), INPUTS))
            calls.append(indices)
            return np.concatenate([demos[i]["actions"][tick*roles[i]:(tick+1)*roles[i]] for i in indices])

        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor interference")):
            batch = episodes_batch(args, replay)
        self.assertEqual(len(calls), max(durations))
        self.assertLess(len(calls[-1]), len(args))
        for actual, expected in zip(batch, demos, strict=True):
            self.assert_same(actual, expected)

    def test_simultaneous_kickoff_collision_preserves_each_physical_grade(self):
        # RocketSim can resolve simultaneous impacts in a different order
        # even on repeated serial runs. Compare the exact approach, controls,
        # contact angle, time and every real grade across the follow-through.
        args = ("kickoff", 3, 0, 0.)
        first = episode(*args)
        self.assertTrue(first["success"])
        inputs = iter(first["actions"])
        rows = episodes_batch([args]*4, lambda x, _: np.tile(next(inputs), (len(x), 1)))
        skill = curriculum("kickoff")
        for row in rows:
            np.testing.assert_array_equal(row["actions"], first["actions"])
            np.testing.assert_array_equal(row["states"][:30], first["states"][:30])
            for key in ("success", "seconds", "error", "progress"):
                self.assertEqual(row[key], first[key])
            for i, spec in enumerate(skill.levels, 1):
                stage = dict(level=i, practiceRadius=spec.radius)
                self.assertEqual(measures(skill, stage, [row])[0], measures(skill, stage, [first])[0])

    def test_independent_policy_history_and_seeded_fields_match_serial(self):
        def steer(states):
            choices = np.zeros((len(states), 8), np.int64)
            choices[:, :5] = 1
            choices[:, 0] = 2
            choices[:, 1] = np.where(states[:, 9] < 0., 0, 2)
            choices[:, 6] = states[:, 34] > 0
            return choices

        args = [("car_control", 3, (1 << 188) + 14, .85), ("ground", 1, 10, 0.),
                ("speed_flip", 2, 32, .5), ("joint_pass", 3, 917, .2), ("car_control", 3, 14, .85)]
        serial = [episode(*a, steer) for a in args]
        self.assertFalse(np.array_equal(serial[0]["states"][0], serial[-1]["states"][0]))
        for order in ([0, 1, 2, 3, 4], [4, 2, 0, 3, 0, 1]):
            batch = episodes_batch([args[i] for i in order], lambda states, _: steer(states))
            for actual, index in zip(batch, order, strict=True):
                self.assert_same(actual, serial[index])

    def test_does_not_broadcast_bad_controls_or_swallow_policy_errors(self):
        self.assertEqual(episodes_batch([], lambda *_: self.fail("Unexpected inference")), [])
        args = [("joint_pass", 3, 3, 0.), ("speed", 1, 1, 0.)]
        for values in ([[1]*8], [[1]*8]*5, [[2]*8]*4, [[1.5]*8]*4):
            with self.assertRaises(ValueError):
                episodes_batch(args, lambda *_: values)
        with self.assertRaises(ValueError):
            episodes_batch(args, None)
        with self.assertRaises(StopIteration):
            episodes_batch(args, lambda *_: next(iter(())))

    def test_retry_uses_original_seed_tick_and_role_after_other_arenas_finish(self):
        args = [("car_control", 1, 3, .1), ("joint_pass", 2, 73, .3),
                ("speed", 3, 111, .8), ("joint_pass", 3, 12, .7)]
        def model(x):
            logits = torch.zeros((len(x), 8, 3))
            logits[:, :5, 1] = 1.
            logits[:, 0, 2] = 2.
            logits[:, 5:, 0] = 1.
            logits[:, 1, 2] = torch.where(x[:, 9] < 0., 2., 0.)
            return logits
        originals = episodes_batch(args, Decisions(model, args))
        retries = episodes_batch(args, Decisions(model, args, originals))
        for case, original, retry in zip(args, originals, retries, strict=True):
            self.assert_same(original, episode(*case, controls(model)))
            roles = case[1] if case[0] == "joint_pass" else 1
            reference = controls(model, Random(f"retry/{case[2]}"), len(original["actions"]) // roles)
            self.assert_same(retry, episode(*case, reference))

    def test_near_tie_is_recomputed_with_original_team_shape(self):
        calls = []
        class Remote:
            def logits(self, x):
                result = np.zeros((len(x), 8, 3), dtype=np.float32)
                result[:, :, 0] = 1.
                result[2, 1, 1] = 1.00001
                return result

            def actor(self, x):
                calls.append(len(x))
                return torch.zeros(len(x), 8, 3)
        decisions = predict(Remote(), np.zeros((6, INPUTS), np.float32), [1, 3, 2])
        self.assertEqual(calls, [3])
        self.assertFalse(decisions.any())
