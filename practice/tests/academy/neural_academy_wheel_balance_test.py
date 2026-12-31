"""Exercise loaded-wheel transitions and inverted carries on the actual field."""
from dataclasses import replace
from random import Random
from unittest import TestCase

from academy_audit import starts
from academy_episode import episode
from academy_feedback import measures
from academy_suite import curriculum
from academy_trick import _turtle, demonstrate
from arena import Controls
from neural_freestyle import demonstration, reset
from neural_variation import vary
from simulation import Simulation


class WheelBalanceTests(TestCase):
    def test_inverted_carry_can_correct_the_second_touch_without_spoiling_the_first(self):
        sim = Simulation(21, 1)
        sim.fresh_cars()
        task = reset(sim, 1, 0, "turtle", Random(0), .93, academy=True)
        vary(sim, 0, "turtle", Random(4), task)
        before = sim.neural_frame(0)
        path = demonstrate("turtle", before, 0)
        self.assertGreater(path.params[6], 0)
        self.assertGreater(abs(_turtle(before, path.params[:6])[0]), 2.)
        self.assertEqual(_turtle(before, (*path.params[:6], 0, 0., 0.)), _turtle(before, path.params[:6]))
        # Insufficient nose-down input cannot demonstrate the boost requirement.
        self.assertIsNone(_turtle(before, (path.params[0], .5, *path.params[2:]))[0])
        for command in path:
            done = sim.step_neural(command, Controls())
            after = sim.neural_frame(0)
            _, success = task.step(sim, before, after, command, done)
            if success or task.closed:
                break
            before = after
        self.assertTrue(success)
        self.assertLess(abs(after.me.pos[1]-after.ball[1]), 2.)

    def test_turtle_forecast_survives_the_native_boost_variation(self):
        case = list(starts("turtle", 7, 201221100, 27))[1][1]
        row = episode(*case)
        self.assertTrue(row["success"])

    def test_advanced_entries_allow_precise_control_in_all_team_sizes(self):
        for key in ("two_wheel_drift", "shuffle"):
            with self.subTest(skill=key):
                attempts = [episode(*case) for _, case in starts(key, 7, 201221100, 9)]
                result, _ = measures(curriculum(key), dict(level=7, practiceRadius=2.), attempts)
                self.assertEqual(result["passed"], len(attempts))

    def test_holding_or_tiny_steering_inputs_cannot_claim_a_recovery(self):
        sim = Simulation(4, 1)
        for key in ("two_wheel_drift", "shuffle"):
            for slot in (0, 1):
                for seed in (2, 5):
                    for mode in ("normal", "token", "held"):
                        with self.subTest(skill=key, slot=slot, seed=seed, mode=mode):
                            sim.fresh_cars()
                            task = reset(sim, 1, slot, key, Random(seed), .95, academy=True)
                            before = sim.neural_frame(slot)
                            path = demonstration(key, before, Random(seed))
                            for tick, command in enumerate(path):
                                if mode == "token" and (key == "shuffle" or tick >= 6):
                                    command = replace(command, steer=command.steer*.01)
                                if mode == "held":
                                    command = path[0]
                                controls = [Controls(), Controls()]
                                controls[slot] = command
                                done = sim.step_neural(*controls)
                                after = sim.neural_frame(slot)
                                _, success = task.step(sim, before, after, command, done)
                                if success or task.closed:
                                    break
                                before = after
                            self.assertEqual(success, mode == "normal")
