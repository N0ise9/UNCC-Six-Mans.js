"""Car control learns the response from transitions and predicts from current observations only."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from academy_decisions import Decisions, predict
from academy_episode import episode, episodes_batch
from academy_mechanics import Instruction, Player, _upgrade, cases, controls, learn
from academy_model import Driver
from academy_steering import Steering, _features
from neural_features import INPUTS, LEGACY_WIDTH, OBJECTIVES, V2_WIDTH, commands


class SteeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [episode(*args) for _, args in cases("car_control", 1 << 243, 36, 7, None)]

    def test_learned_inverse_predicts_held_out_steering_from_real_response(self):
        model = Steering()
        model.fit(self.rows[:24])
        self.assertTrue(model.weights.any())
        held = self.rows[24:]
        frames = np.concatenate([r["states"][:-1] for r in held])
        following = np.concatenate([r["states"][1:] for r in held])
        wheel = np.concatenate([r["actions"][:-1, 1] for r in held])-1
        x, ok = _features(frames, following)
        self.assertGreater(ok.sum(), 12)
        self.assertGreater(np.abs(wheel[ok]).sum(), 3)
        self.assertLess(np.abs(x[ok] @ model.weights.numpy() - wheel[ok]).mean(), .1)

    def test_cold_start_scope_mirror_and_restore(self):
        player = Player(Driver(precision=True))
        weights = {k: v for k, v in player.state_dict().items() if not k.startswith("steering.")}
        player.load_state_dict(_upgrade(weights))
        x = np.zeros((6, INPUTS), np.float32)
        x[:, OBJECTIVES["car_control"]] = 1
        x[:, 25] = x[:, 35] = 1
        x[:, 22] = 1800/2300
        x[:, 9] = 340/5200
        x[:, 10] = 5/5200
        x[1, 10] *= -1
        x[2, OBJECTIVES["car_control"]] = 0
        x[2, OBJECTIVES["speed"]] = 1
        x[3, 35] = 0
        x[4, 9] = 900/5200
        x[5, 9] = 180/5200
        choices = np.tile([2, 1, 1, 1, 1, 0, 1, 0], (len(x), 1))
        np.testing.assert_array_equal(player.steering.apply_to(x, choices), choices)
        player.steering.fit(self.rows)
        result = player.steering.apply_to(x, choices)
        self.assertTrue(1 < result[0, 1] < 2)
        self.assertAlmostEqual(result[0, 1], 2 - result[1, 1], places=6)
        np.testing.assert_array_equal(result[2:], choices[2:])
        np.testing.assert_array_equal(result[:, 2:], choices[:, 2:])
        restored = Player(Driver(precision=True))
        restored.load_state_dict(player.state_dict())
        np.testing.assert_array_equal(restored.steering.apply_to(x, choices), result)
        self.assertTrue(torch.equal(restored.steering.moments, player.steering.moments))

    def test_powerslide_inherits_the_learned_fine_steering_after_release(self):
        player = Player(Driver(precision=True))
        player.steering.fit(self.rows)
        x = np.zeros((3, INPUTS), np.float32)
        x[:, OBJECTIVES["powerslide"]] = 1
        x[:, 25] = x[:, 35] = 1
        x[:, 22] = 1800/2300
        x[:, 9] = 340/5200
        x[:, 10] = 5/5200
        choices = np.tile([2, 1, 1, 1, 1, 0, 1, 0], (len(x), 1))
        choices[1, 7] = 1
        choices[2, 5] = 1
        actual = player.steering.apply_to(x, choices)
        self.assertTrue(1 < actual[0, 1] < 2)
        np.testing.assert_array_equal(actual[1:], choices[1:])

    def test_all_axes_are_fractional_on_first_decision_for_every_skill_and_open_play(self):
        x = np.zeros((len(OBJECTIVES)+1, INPUTS), np.float32)
        for i, objective in enumerate(OBJECTIVES.values()):
            x[i, objective] = 1
        # Negative throttle applies a gentle brake, pitch and roll stay distinct.
        expected = np.array([-.025, .375, -.75, .025, .975], np.float32)
        probabilities = np.stack((np.maximum(-expected, 0), 1-np.abs(expected), np.maximum(expected, 0)), axis=1)
        logits = np.zeros((len(x), 8, 3), np.float32)
        logits[:, :5] = np.log(np.maximum(probabilities, 1e-9))
        logits[:, 5:] = [[0., -1., -1e9], [-2., 0., -1e9], [0., -3., -1e9]]
        choices = logits.argmax(axis=2)
        model = Steering()
        for historical_count in (0, 100):
            model.analog_examples.fill_(historical_count)
            model.axis_examples.fill_(historical_count)
            output = model.apply_to(x, choices, logits)
            np.testing.assert_allclose(output[:, :5]-1, np.tile(expected, (len(x), 1)), atol=1e-6)
            np.testing.assert_array_equal(output[:, 5:], choices[:, 5:])
            self.assertAlmostEqual(commands(output[0]).throttle, -.025, places=6)

    def test_serial_batch_and_retry_run_the_same_frozen_steering(self):
        class Approach:
            steering = Steering()

            def __call__(self, states):
                # Replay a straight run-up in car coordinates, with a turn
                # driven by the sightline and angular velocity at each tick.
                logits = torch.zeros((len(states), 8, 3))
                logits[:, 0, 2] = 1
                logits[:, 2:5, 1] = 1
                turn = states[:, LEGACY_WIDTH]*np.pi - .33*states[:, 33]
                logits[:, 1, 1] = .03
                logits[:, 1, 0] = -turn
                logits[:, 1, 2] = turn
                logits[:, 6, 1] = (turn.abs() < .4).float()
                return logits

        pilot = Approach()
        pilot.steering.fit(self.rows)
        args = [case for _, case in cases("car_control", 1 << 244, 9, 7, None)]
        frozen = pilot.steering.moments.clone()
        trials = episodes_batch(args, Decisions(pilot, args))
        retry = Decisions(pilot, args, trials)
        changed = episodes_batch(args, retry)
        self.assertTrue(any((r["actions"][:, 1] % 1 != 0).any() for r in trials))
        for i, (original, alternative) in enumerate(zip(trials, changed)):
            serial = episode(*args[i], controls(pilot))
            np.testing.assert_array_equal(original["actions"], serial["actions"])
            k = retry.change[i]
            np.testing.assert_array_equal(original["actions"][:k], alternative["actions"][:k])
            self.assertEqual(np.sum(original["actions"][k] != alternative["actions"][k]), 1)
        self.assertTrue(torch.equal(frozen, pilot.steering.moments))

    def test_pressure_demonstration_requires_a_lost_race_and_a_verified_repair(self):
        args = ("car_control", 2, 22, .96)
        guide = Instruction(7, 2., 3)
        states = np.zeros((1, INPUTS), np.float32)
        states[0, [34, 35]] = 1
        miss = dict(states=states, success=False)
        good = dict(success=True, error=.75, progress=1., seconds=1.3, stability=.75, efficiency=.8)

        def retry(*params):
            self.assertEqual(params[:-1], args)
            self.assertEqual(params[-1](states)[0, 6], 1)
            return dict(good)

        pilot = lambda x: torch.zeros((len(x), 8, 3))
        with patch.object(Instruction, "demonstrate", return_value={"proposals": 1}) as original, \
                patch("academy_mechanics.episode", side_effect=retry) as replay:
            guide.for_attempt(args, pilot, miss)
            states[0, V2_WIDTH+26] = -.4
            guide.for_attempt(args, pilot, dict(miss, success=True, error=good["error"]))
            self.assertFalse(replay.called)
            self.assertEqual(guide.for_attempt(args, pilot, miss), dict(good, proposals=1, earlierBoost=True))
            good["error"] = 2.01
            self.assertEqual(guide.for_attempt(args, pilot, miss), {"proposals": 3})
            self.assertEqual(original.call_count, 3)
            self.assertFalse(miss["success"])

    def test_wide_approach_gets_a_later_burn_only_after_first_line_fails(self):
        states = np.zeros((2, INPUTS), np.float32)
        states[:, [34, 35, V2_WIDTH+26]] = [1., 1., -.4]
        states[:, LEGACY_WIDTH] = [.44, .32]
        pilot = lambda x: torch.zeros((len(x), 8, 3))
        actions = []

        def try_line(*args):
            actions.append(args[-1](states)[:, 6].tolist())
            return dict(success=True, error=.3 if not actions[-1][0] else 2.1, progress=1.,
                        seconds=1.3, stability=.75, efficiency=.8)

        with patch("academy_mechanics.episode", side_effect=try_line):
            row = Instruction(7, 2., 2).for_attempt(("car_control", 2, 22, .96), pilot,
                                                  dict(states=states, success=False))
        self.assertEqual(actions, [[1, 1], [0, 1]])
        self.assertTrue(row["earlierBoost"])
        self.assertEqual(row["proposals"], 2)

    def test_slide_repairs_a_lost_race_or_inaccurate_exit_without_crediting_the_miss(self):
        guide = Instruction(7, 2., 2)

        def pilot(actions):
            it = iter(actions)
            return lambda states: next(it, actions[-1]).copy()[None, :]

        for race in (True, False):
            args = ("powerslide", 3, 20, .96) if race else ("powerslide", 1, 0, .96)
            clean = episode(*args)
            self.assertTrue(clean["success"])
            self.assertLess(clean["error"], 2.)
            actions = clean["actions"].copy()
            if race:
                actions[np.flatnonzero(actions[:, 6])[0], 6] = 0
            else:
                actions[-2, 1] = (actions[-2, 1]+1) % 3
            miss = episode(*args, pilot(actions))
            self.assertEqual(miss["success"], not race)
            if not race:
                self.assertGreater(miss["error"], 2.)
            with patch("academy_mechanics.controls", side_effect=pilot), \
                    patch.object(Instruction, "demonstrate", side_effect=AssertionError("Unexpected fallback")):
                repair = guide.for_attempt(args, actions, miss)
            self.assertEqual(bool(repair.get("earlierBoost")), race)
            self.assertTrue(repair["success"])
            self.assertLess(repair["error"], 2.)
            np.testing.assert_array_equal(repair["actions"], clean["actions"])
            self.assertEqual(miss["success"], not race)
            if not race:
                self.assertGreater(miss["error"], 2.)
            with patch.object(Instruction, "_retry_slide", side_effect=AssertionError("Unexpected retry")):
                guide.for_attempt(args, clean["actions"], clean)

    def test_noisy_endpoints_and_opposite_directions_remain_discrete(self):
        x = np.zeros((1, INPUTS), np.float32)
        x[:, OBJECTIVES["recovery"]] = 1
        logits = np.log(np.array([[
            [.999, .0009, .0001], [.0001, .0009, .999], [.46, .1, .44],
            [.077, .84, .083], [.025, .955, .02], [.4, .6, .001],
            [.6, .4, .001], [.7, .3, .001]]], np.float32))
        actions = predict(lambda _: torch.from_numpy(logits), x, [1])
        np.testing.assert_array_equal(actions, [[0, 2, 0, 1, 1, 1, 0, 0]])
        self.assertEqual(commands(actions[0]).roll, 0.)

    def test_serial_and_batched_landing_calibration_follow_analog_decoding(self):
        class Landing:
            def apply_to(self, states, choices):
                choices[:, 2] = choices[:, 1]
                return choices

        class Pilot:
            landing = Landing()
            steering = Steering()

            def __call__(self, x):
                logits = torch.tensor([[[-20., np.log(3.), 0.]]*5 + [[0., 1., -1e9]]*3],
                                      dtype=torch.float32).repeat(len(x), 1, 1)
                logits[:, 2] = torch.tensor([-20., 0., -20.])
                return logits

        class Remote:
            actor = Pilot()

            def logits(self, states):
                return self.actor(states).numpy()

        x = np.zeros((2, INPUTS), np.float32)
        for actor, sizes in ((Pilot(), [2]), (Remote(), [1, 1])):
            actual = predict(actor, x, sizes)
            np.testing.assert_allclose(actual, np.tile([1.25]*5 + [1, 1, 1], (2, 1)))

        # Legacy actions can be integers. The divergent suffix must retain
        # the new policy's fractional decisions after replaying that prefix.
        old = dict(states=x[:1], actions=np.ones((1, 8), dtype=np.int64))
        retry = Decisions(Pilot(), [("recovery", 1, 24, .4)], [old])
        retry(x[:1], [0])
        np.testing.assert_allclose(retry(x[1:], [0]), [[1.25]*5 + [1, 1, 1]])

    def test_recovery_instructor_preserves_real_fractional_air_commands(self):
        from academy_episode import _Proposal
        from arena import Controls
        with patch.object(_Proposal, "command", return_value=Controls(throttle=.75, pitch=.25, yaw=-.5, roll=.625)):
            row = episode("recovery", 1, 9, .15)
        np.testing.assert_array_equal(row["actions"][:, [0, 2, 3, 4]],
            np.tile([1.75, 1.25, .5, 1.625], (len(row["actions"]), 1)))
        replay = iter(row["actions"])
        repeat = episode("recovery", 1, 9, .15, lambda _: [next(replay)])
        np.testing.assert_array_equal(row["actions"], repeat["actions"])
        self.assertEqual(row["success"], repeat["success"])
        self.assertEqual(row["error"], repeat["error"])

    def test_recovery_landing_corridor_alternative_replays_real_inputs(self):
        # The original teacher levels out, then descends onto the ball.
        _, args = list(cases("recovery", 932675079631122, 90, 1, None))[16]
        for variant in range(3):
            self.assertFalse(episode(*args, variant=variant)["success"])
        instructor = Instruction(1, 50., 3)
        repaired = instructor.demonstrate(args)
        self.assertTrue(repaired["success"])
        self.assertEqual(repaired["proposals"], 1)
        self.assertTrue(repaired["actions"][:, 6].any())
        actions = iter(repaired["actions"])
        repeated = episode(*args, lambda _: [next(actions)])
        self.assertTrue(repeated["success"])
        self.assertEqual(repaired["error"], repeated["error"])
        idle = episode(*args, lambda x: np.tile([1,1,1,1,1,0,0,0], (len(x),1)))
        self.assertFalse(idle["success"])

    def test_fractional_target_and_mask_are_preserved_for_all_axes(self):
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(1, 24, bias=False)
                torch.nn.init.zeros_(self.net.weight)

            def forward(self, states):
                return self.net(states).view(-1, 8, 3)

        for axis in range(5):
            model = Policy()
            hint = dict(states=np.ones((1, 1), np.float32), actions=np.full((1, 8), -100, np.float32))
            hint["actions"][0, axis] = 1.25
            learn(model, torch.optim.SGD(model.parameters(), lr=.1), [(hint, 1.)], 9, 1)
            weights = model.net.weight.detach().view(8, 3)
            self.assertEqual(torch.where(weights.any(1))[0].tolist(), [axis])
            torch.testing.assert_close(weights[axis], .1*(torch.tensor([0., .75, .25])-1/3))
