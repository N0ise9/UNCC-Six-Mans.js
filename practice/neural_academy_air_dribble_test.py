"""Check the Air Dribble instructor against native contacts, in both directions."""
from math import pi
from random import Random
import unittest

from academy_metrics import Precision
from arena import Controls
from neural_air import demonstration, reset
from simulation import Simulation


class AirDribbleInstructorTests(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation(1, 1)

    def run_carry(self, slot, start, drill, variant):
        before = start
        precision = Precision("air_dribble", before)
        controls = [Controls(), Controls()]
        for proposal in demonstration("air_dribble", start, Random(0), variant=variant):
            command = proposal(before) if callable(proposal) else proposal
            controls[slot] = command
            done = self.sim.step_neural(*controls)
            after = self.sim.neural_frame(slot)
            precision.observe(before, after, command)
            _, success = drill.step(self.sim, before, after, command, done)
            if success:
                self.assertTrue(drill.approach.aligned)
                self.assertEqual(drill.count, 3)
                return precision.error()
            if done or drill.closed:
                break
            before = after
        return None

    def test_large_turn_reaches_three_distinct_centered_hits(self):
        # Start on the ball's line of travel but facing well off it. The old
        # fixed four-tick pulse never removed enough yaw on these starts.
        turns = set()
        for seed in range(120):
            slot = seed % 2
            self.sim.fresh_cars()
            drill = reset(self.sim, 1, slot, "air_dribble", Random(seed), .75)
            start = self.sim.neural_frame(slot)
            if start.ball[0] != start.me.pos[0]:
                continue
            error = start.me.yaw - start.me.direction * pi / 2
            self.assertGreater(abs(error), .32)
            turns.add((slot, error > 0))
            result = self.run_carry(slot, start, drill, 0)
            self.assertIsNotNone(result)
            self.assertLessEqual(result, 2.)
            if len(turns) == 4:
                break
        self.assertEqual(len(turns), 4)

    def test_feedback_carries_a_ball_with_lateral_drift(self):
        qualified = set()
        for seed in range(100, 180):
            slot = seed % 2
            self.sim.fresh_cars()
            drill = reset(self.sim, 1, slot, "air_dribble", Random(seed), .26)
            start = self.sim.neural_frame(slot)
            if abs(start.ball[0] - start.me.pos[0]) < 10:
                continue
            result = self.run_carry(slot, start, drill, 2)
            if result is not None and result <= 2.:
                qualified.add(slot)
        self.assertEqual(qualified, {0, 1})


if __name__ == "__main__":
    unittest.main()
