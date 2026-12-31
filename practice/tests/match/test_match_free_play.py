"""Direct-control checks using real physics and in-memory policies."""
from dataclasses import replace
from math import pi
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from arena import Controls
import match_freedom
from match_free_play import Adapter, play
from match_live import SHAPES
from match_policy import BASE_WIDTH, INDEX, N
import match_rollout
from simulation import Simulation, rs
from tests.match.test_match_kickoff import motor


def zeros(shapes):
    return tuple(np.zeros(shape, np.float32) for shape in shapes)


def motors(size):
    return patch("match_skills.Skills", side_effect=[motor() for _ in range(2*size)])


class DirectCommands(unittest.TestCase):
    def test_all_eight_channels_including_kickoff_and_intermediate_packets(self):
        sim = Simulation(91, 1)
        sim.reset("kickoff")
        f = sim.neural_frame(0)
        weights = zeros(match_freedom.SHAPES)
        weights[-1][:5] = (9., -9., 9., -9., 9.)
        weights[-1][10:13] = 20.
        driver = Adapter(weights, None)
        proposal = Controls(-.2, .2, -.3, .4, -.5, True, False, True)
        command, record = driver.step(f, None, proposal)
        self.assertIsNone(record)
        self.assertEqual(command, Controls(1., -1., 1., -1., 1., False, True, False))
        # A new packet can change the reference. Retain the same deltas and
        # button toggles without running another decision or guard.
        updated = driver.refine(replace(f, time=f.time+1/120), Controls(-.7, boost=True))
        self.assertAlmostEqual(updated.throttle, .5)
        self.assertEqual((updated.jump, updated.boost, updated.handbrake), (True, False, True))

    def test_context_tracks_executed_controls_and_causal_reference(self):
        sim = Simulation(15, 1)
        sim.reset("midfield")
        f = sim.neural_frame(0)
        driver = Adapter(zeros(match_freedom.SHAPES), np.random.default_rng(4))
        proposal = Controls(.3, .8, -.7, -.3, -.2, True, False, True)
        _, (x, _, _) = driver.step(f, None, proposal, key="car_control")
        self.assertEqual((x.dtype, x.shape), (np.float32, (match_freedom.INPUTS,)))
        np.testing.assert_array_equal(x[-17:-9], np.zeros(8))
        np.testing.assert_allclose(x[-9:], [1., .3, .8, -.7, -.3, -.2, 1., 0., 1.])
        self.assertFalse(x[BASE_WIDTH-N:BASE_WIDTH].any())
        # An actual fractional-brake pulse replaces the requested throttle.
        driver.executed(Controls(-1., -.25, .75, -.5, .35, False, True, False))
        later = replace(f, time=f.time+1/15, flip_available=False)
        _, (y, _, _) = driver.step(later, None, Controls(), key="pathing")
        np.testing.assert_allclose(y[-17:-9], [-1., -.25, .75, -.5, .35, 0., 1., 0.])
        np.testing.assert_array_equal(y[-9:], np.zeros(9))
        self.assertEqual(y[BASE_WIDTH-N+INDEX["car_control"]], 1.)
        self.assertEqual(y[BASE_WIDTH-N+INDEX["pathing"]], 0.)

    def test_unchanged_channel_precision_survives_the_entire_window(self):
        sim = Simulation(82, 1)
        sim.reset("attack")
        f = sim.neural_frame(0)
        reference = Controls(.123456789012, -.19453, .81238, -.191111, .23123, False, True)
        driver = Adapter(zeros(match_freedom.SHAPES), None)
        self.assertIs(driver.step(f, None, reference)[0], reference)
        for i in range(1, 8):
            updated = replace(reference, steer=i*.065, jump=i == 3, boost=i < 4)
            self.assertIs(driver.refine(replace(f, time=f.time+i/120), updated), updated)


class DirectMatches(unittest.TestCase):
    def setUp(self):
        self.foundation = zeros(SHAPES)
        self.weights = zeros(match_freedom.SHAPES)
        for w in (*self.foundation, *self.weights):
            w.flags.writeable = False

    def test_benchmark_matches_the_protected_reference_and_never_emits_samples(self):
        for size, side in ((1, 0), (2, 1), (3, 0)):
            with self.subTest(size=size, side=side):
                args = size, side, "midfield", 351+size, 1, False
                with motors(size):
                    baseline = play(Path(), self.foundation, None, *args)
                with motors(size):
                    result = play(Path(), self.foundation, self.weights, *args)
                with motors(size):
                    reference = match_rollout.play(Path(), self.foundation, self.foundation, *args)
                self.assertEqual(result, baseline)
                self.assertEqual(result["paths"], [])
                self.assertEqual(result["counts"]["decisions"], size*15)
                self.assertEqual(result["counts"]["changed"], 0)
                for key in ("reward", "goalsAgainst", "goalsFor", "touches", "boostPickups"):
                    self.assertAlmostEqual(result["counts"][key], reference["counts"].get(key, 0))
        for start in ("buildup", "cross"):
            with self.assertRaises(ValueError):
                play(Path(), self.foundation, self.weights, 1, 0, start, 5, 1, False)

    def test_training_per_seat_rewards_and_terminal_actions(self):
        with motors(3):
            result = play(Path(), self.foundation, self.weights, 3, 1, "transition", 213, 1, True)
        c, paths = result["counts"], result["paths"]
        self.assertEqual(len(paths), 3)
        self.assertEqual(c["decisions"], 45)
        self.assertGreater(c["changed"], 0)
        for path in paths:
            self.assertEqual(len(path), 15)
            self.assertTrue(path[-1][-1])
            self.assertTrue(all(np.isfinite(reward) for _, reward, _ in path))
        self.assertAlmostEqual(c["reward"], sum(r for p in paths for _, r, _ in p)/3)
        self.assertEqual(c["wins"]+c["draws"]+c["losses"], 1)

    def _fixture(self, us, them, ball):
        def reset(sim, start):
            match_rollout.reset(sim, start)
            if start == "kickoff":
                return
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(*ball)))
            sim._cars[0].set_state(us)
            sim._cars[1].set_state(them)
            sim._observe()

        def sample(_, x, rng):
            return Controls(1.), x

        with motors(1), patch("match_free_play.reset", reset), patch("match_freedom.sample", sample):
            return play(Path(), self.foundation, self.weights, 1, 0, "midfield", 214, 1, True)

    def test_own_goal_charges_the_impact_and_resets_inputs_before_kickoff(self):
        us = rs.CarState(pos=rs.Vec(0, -4550, 17), vel=rs.Vec(0, -1650, 0),
                         rot_mat=rs.Angle(yaw=-pi/2).as_rot_mat())
        result = self._fixture(us, rs.CarState(pos=rs.Vec(1800, 900, 17)), (0, -4750, 93))
        c, path = result["counts"], result["paths"][0]
        self.assertEqual((c["ownGoalTouches"], c["goalsAgainst"], c["losses"]), (1, 1, 1))
        first, end = [i for i, (_, _, done) in enumerate(path) if done]
        self.assertTrue(0 < first < end == 14)
        self.assertLess(path[0][1], -.3)  # delayed own-goal charge on the actual touch
        self.assertLess(path[first][1], -3.)
        np.testing.assert_array_equal(path[first+1][0][-17:-9], np.zeros(8))
        self.assertAlmostEqual(c["reward"], sum(r for _, r, _ in path))

    def test_verified_large_pickup_and_demolition(self):
        us = rs.CarState(pos=rs.Vec(3584, 0, 17), boost=0.)
        result = self._fixture(us, rs.CarState(pos=rs.Vec(-1800, 900, 17)), (0, 1500, 93))
        self.assertEqual(result["counts"]["largeBoostPickups"], 1)
        self.assertAlmostEqual(result["paths"][0][0][1], .055)
        them = rs.CarState(pos=rs.Vec(0, -220, 17), vel=rs.Vec(0, 2290, 0), boost=100.,
                           rot_mat=rs.Angle(yaw=pi/2).as_rot_mat())
        result = self._fixture(rs.CarState(pos=rs.Vec(0, 0, 17)), them, (0, 1500, 93))
        _, reward, done = result["paths"][0][0]
        self.assertTrue(done)
        self.assertLess(reward, -.13)


if __name__ == "__main__":
    unittest.main()
