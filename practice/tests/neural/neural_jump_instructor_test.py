"""Dodge and double-jump instructor checks in the native simulator."""
from random import Random
from unittest import TestCase

from academy_metrics import Precision
from arena import Controls
from neural_attacks import _jump_arena, demonstration, reset
from neural_variation import vary
from simulation import Simulation


class JumpInstructorTests(TestCase):
    def setUp(self):
        self.sim = Simulation(8371)

    def attempt(self, skill, seed, variant):
        slot = seed % 2
        self.sim.fresh_cars()
        task = reset(self.sim, 1, slot, skill, Random(seed), 1.)
        vary(self.sim, slot, skill, Random(seed ^ 392081), task)
        before = self.sim.neural_frame(slot)
        precision = Precision(skill, before)
        for proposal in demonstration(skill, before, Random(seed), variant=variant):
            cmd = proposal(before) if callable(proposal) else proposal
            controls = [Controls(), Controls()]
            controls[slot] = cmd
            done = self.sim.step_neural(*controls)
            after = self.sim.neural_frame(slot)
            precision.observe(before, after, cmd)
            _, won = task.step(self.sim, before, after, cmd, done)
            if won:
                if skill == "dodge":
                    self.assertTrue(task.lateral and task.landed >= 2)
                else:
                    self.assertIsNotNone(task.double)
                    self.assertIsNone(task.flip)
                    self.assertEqual(task.boosted, 0.)
                return precision.error()
            if task.closed or done:
                break
            before = after
        return float("inf")

    def test_high_level_instructors_hit_the_target_on_both_teams(self):
        for skill in ("dodge", "double_jump"):
            for seed in range(78525, 78549):
                with self.subTest(skill=skill, seed=seed):
                    self.assertTrue(any(self.attempt(skill, seed, i) <= 2. for i in range(3)))

    def test_forecast_cannot_consume_the_real_jump_or_advance_the_scenario(self):
        reset(self.sim, 1, 0, "double_jump", Random(3172), 1.)
        before = self.sim.neural_frame(0)
        clock, rng = self.sim._arena.tick_count, self.sim._random.getstate()
        forecast = _jump_arena()
        self.assertIsNot(forecast, self.sim._arena)
        first = demonstration("double_jump", before, self.sim._random)
        for i in range(12):
            self.assertEqual(demonstration("double_jump", before, Random(i)), first)
            self.assertIs(_jump_arena(), forecast)
            self.assertFalse(forecast.get_cars())
        self.assertEqual(clock, self.sim._arena.tick_count)
        self.assertEqual(rng, self.sim._random.getstate())
        self.assertEqual(before, self.sim.neural_frame(0))
