from dataclasses import replace
from random import Random
from unittest import TestCase

from academy_metrics import Precision
from academy_pogo import plan
from arena import Controls
from neural_freestyle import reset
from simulation import Simulation


class PogoInstructorTests(TestCase):
    def fly(self, sim, slot, seed, level, variant, unpowered=False):
        sim.fresh_cars()
        drill = reset(sim, len(sim._cars)//2, slot, "pogo", Random(seed), level, academy=True)
        before = sim.neural_frame(slot)
        metric = Precision("pogo", before)
        controls = [Controls()] * len(sim._cars)
        for action in plan(before, variant):
            controls[slot] = replace(action, boost=False) if unpowered else action
            done = sim.step_neural(*controls)
            after = sim.neural_frame(slot)
            metric.observe(before, after, controls[slot])
            _, ok = drill.step(sim, before, after, controls[slot], done)
            if ok:
                self.assertTrue(drill.bounced)
                self.assertGreater(drill.burn, 3)
                self.assertGreater(after.me.pos[2], 190)
                self.assertGreater(after.me.vel[2], 0)
                self.assertLess(abs(after.me.roll), .9)
                return metric.error()
            if drill.closed:
                break
            before = after
        return None

    def test_timing_follows_descent_on_both_teams(self):
        sim = Simulation(42, 3)
        for slot in (4, 5):
            precise = 0
            for seed in range(9):
                for variant in range(3):
                    error = self.fly(sim, slot, seed, (.7, .85, 1.)[seed % 3], variant)
                    if error is not None and error <= 2:
                        precise += 1
                        break
            self.assertGreaterEqual(precise, 7)
            self.assertIsNone(self.fly(sim, slot, 0, 1., 0, unpowered=True))
