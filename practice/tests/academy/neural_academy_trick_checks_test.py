"""Run the dashboard observations alongside the real specialty and freestyle drills."""
from random import Random
from unittest import TestCase

import academy_trick_checks as checks
from arena import Controls
from neural_drills import Attempt
import neural_freestyle
import neural_specials
from simulation import Simulation


class TrickCheckTests(TestCase):
    def setUp(self):
        self.sim = Simulation(42)
        self.labels = {}

    def attempt(self, module, skill, slot, seed, *, idle=False):
        rng = Random(seed)
        self.sim.fresh_cars()
        task = module.reset(self.sim, 1, slot, skill, rng, 0.)
        drill = Attempt(task, skill)
        before = self.sim.neural_frame(slot)
        path = [] if idle else module.demonstration(skill, before, rng if module is neural_specials else Random(seed))
        met = set()

        def check(label, value, reason):
            self.assertIn(type(value), (bool, type(None)))
            self.assertTrue(0 < len(label) <= 120 and 0 < len(reason) <= 120)
            rows.append((label, reason))
            if value:
                met.add(label)

        for tick in range(90):
            actions = [Controls(), Controls()]
            if tick < len(path):
                step = path[tick]
                actions[slot] = step(before) if callable(step) else step
            done = self.sim.step_neural(*actions) or tick == 89
            after = self.sim.neural_frame(slot)
            _, success = drill.step(self.sim, before, after, actions[slot], done)
            rows = []
            checks.observe(check, skill, task, before, after, actions[slot], success, sim=self.sim)
            if skill == "chip_shoot":
                # The chip must need its follow-up and that second touch
                # must score. These are distinct pieces of evidence.
                self.assertEqual(len(rows), 6 + int(task.approach is not None))
            else:
                self.assertTrue(2 <= len(rows) <= 5)
            self.assertEqual(self.labels.setdefault(skill, rows), rows)
            if success:
                self.assertEqual(met, {label for label, _ in rows})
                return True
            if done or drill.finished:
                break
            before = after
        return False

    def test_each_drill_reports_the_same_steps_on_idle_and_verified_attempts(self):
        # The native tests' reproducible demonstrations include both teams
        # and wall pinches whose hit point is unavailable in the next frame.
        for skill, seed in zip(neural_specials.DEMOS, (75, 0, 4, 1, 3, 2, 0, 2, 4, 20, 20), strict=True):
            with self.subTest(skill=skill):
                self.assertFalse(self.attempt(neural_specials, skill, seed % 2, seed, idle=True))
                self.assertTrue(self.attempt(neural_specials, skill, seed % 2, seed))
        for skill in neural_freestyle.DEMOS:
            with self.subTest(skill=skill):
                self.assertFalse(self.attempt(neural_freestyle, skill, 0, 2, idle=True))
                for slot in (0, 1):
                    seeds = range(64) if skill == "turtle" else (2, 4, 8)
                    self.assertTrue(any(self.attempt(neural_freestyle, skill, slot, seed) for seed in seeds))
        self.assertEqual(set(self.labels), set(checks.SKILLS))
