"""Require real airborne saves and clearances on both sides of the field."""
from dataclasses import replace
from random import Random
import unittest

from academy_deflections import Deflections
from academy_metrics import Precision
from academy_wall_defense import plan
from arena import Controls
from neural_tactics import reset
from simulation import Simulation


class WallDefenseTests(unittest.TestCase):
    def run_defense(self, sim, skill, seed, slot, level, *, omit=None):
        sim.fresh_cars()
        size = len(sim._cars) // 2
        drill = reset(sim, size, slot, skill, Random(seed), level, academy=True)
        before = sim.neural_frame(slot)
        metric = Precision(skill, before)
        outcome = Deflections(skill)
        controls = [Controls()] * (2 * size)
        for action in plan(skill, before):
            if omit == "turn":
                action = replace(action, steer=0.)
            if omit == "jump":
                action = replace(action, jump=False)
            controls[slot] = action
            done = sim.step_neural(*controls)
            after = sim.neural_frame(slot)
            metric.observe(before, after, action)
            _, ok = drill.step(sim, before, after, action, done)
            reason = outcome.observe(before, after, size, ok)
            if ok:
                self.assertTrue(drill.lined_up and drill.launched and after.touched)
                self.assertFalse(reason)
                self.assertTrue(outcome.flight.direct)
                if skill == "squishy_save":
                    self.assertIsNotNone(outcome.incoming)
                return metric.error()
            if done or drill.failed:
                break
            before = after
        return None

    def test_near_wing_on_both_approach_sides(self):
        sims = [Simulation(80, size) for size in (1, 2, 3)]
        for skill in ("squishy_save", "backboard_clear"):
            for team in (0, 1):
                with self.subTest(skill=skill, team=team):
                    precise = 0
                    for seed in range(12):
                        sim = sims[seed % 3]
                        error = self.run_defense(sim, skill, seed, len(sim._cars)-2+team,
                                                 (0., .5, 1.)[seed // 4])
                        precise += error is not None and error <= 2.
                    self.assertGreaterEqual(precise, 10)

    def test_turn_and_surface_jump_are_indispensable(self):
        sim = Simulation(42)
        for skill in ("squishy_save", "backboard_clear"):
            for omit in ("turn", "jump"):
                for seed in (0, 1):
                    self.assertIsNone(self.run_defense(sim, skill, seed, 0, 1., omit=omit))
