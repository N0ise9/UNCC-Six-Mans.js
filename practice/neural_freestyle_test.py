"""Check trick outcomes separately from match qualification."""
from random import Random
from unittest import TestCase

from arena import Controls
from neural_drills import Attempt
from neural_freestyle import DEMOS, SKILLS, demonstration, reset
from simulation import Simulation


class FreestyleTests(TestCase):
    def setUp(self):
        self.sim = Simulation(61)

    def run_trick(self, name, slot, seed, action=None):
        drill = Attempt(reset(self.sim, 1, slot, name, Random(seed), 0.))
        frame = self.sim.neural_frame(slot)
        path = demonstration(name, frame, Random(seed)) if action is None else []
        total = 0.
        for i in range(90):
            commands = [Controls(), Controls()]
            commands[slot] = action if action else path[i] if i < len(path) else Controls()
            done = self.sim.step_neural(*commands) or i == 89
            after = self.sim.neural_frame(slot)
            reward, ok = drill.step(self.sim, frame, after, commands[slot], done)
            total += reward
            self.assertLessEqual(total, .60001)
            if ok:
                self.assertAlmostEqual(total, .6)
                return True
            if done:
                break
            frame = after
        return False

    def test_verified_timed_tricks_on_both_teams(self):
        for name in DEMOS:
            for slot in (0, 1):
                with self.subTest(name=name, slot=slot):
                    self.assertTrue(any(self.run_trick(name, slot, seed) for seed in (2, 4, 8)))

    def test_straight_driving_cannot_complete_tricks(self):
        for name in SKILLS:
            self.assertFalse(self.run_trick(name, 0, 4, Controls(throttle=1.)), name)

    def test_regular_dodge_and_neutral_jump_are_not_stalls(self):
        for move in (Controls(jump=True), Controls(jump=True, yaw=1., roll=1.)):
            self.assertFalse(self.run_trick("stall", 1, 4, move))
