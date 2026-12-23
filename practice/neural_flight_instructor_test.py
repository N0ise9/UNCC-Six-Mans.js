"""Native high-difficulty starts for the flight and freestyle instructors."""
from math import atan2, degrees
from random import Random
from unittest import TestCase

from arena import Controls
from neural_drills import MODULES
from neural_variation import vary
from simulation import Simulation


class FlightInstructorTests(TestCase):
    def attempt(self, skill, seed, variant=0):
        sim, slot = Simulation(9876), seed % 2
        module = MODULES[skill]
        task = module.reset(sim, 1, slot, skill, Random(seed), 1.)
        vary(sim, slot, skill, Random(seed ^ 392081), task)
        before = sim.neural_frame(slot)
        actions = []
        for proposed in module.demonstration(skill, before, Random(seed), variant=variant):
            cmd = proposed(before) if callable(proposed) else proposed
            actions.append((before, cmd))
            controls = [Controls(), Controls()]
            controls[slot] = cmd
            done = sim.step_neural(*controls)
            after = sim.neural_frame(slot)
            _, success = task.step(sim, before, after, cmd, done)
            if done or success or task.closed:
                break
            before = after
        return actions, task, after, success

    def test_sonic_flip_corrects_heading_on_ground_before_the_first_jump(self):
        for seed in range(20, 32):
            actions, _, after, success = self.attempt("sonic_flip", seed)
            self.assertTrue(success, seed)
            self.assertFalse(any(cmd.boost for _, cmd in actions))
            self.assertLess(abs(degrees(atan2(after.me.vel[0], after.me.direction * after.me.vel[1]))), 2.)

    def test_lix_jump_drives_up_the_wall_before_taking_off(self):
        for seed in (0, 1):
            actions, task, after, success = self.attempt("lix_jump", seed)
            self.assertLess(actions[0][0].me.pos[2], 30)
            start = next(frame.me for frame, cmd in actions if cmd.jump)
            self.assertTrue(start.grounded and abs(start.pos[0]) > 4060 and start.pos[2] > 200)
            self.assertTrue(success and task.bounced and task.guided and after.flip_available)

    def test_both_reset_approaches_use_measured_alignment_and_earn_a_flip(self):
        for skill, seeds in (("flip_reset", (9, 12)), ("pancake", (1, 2))):
            for seed in seeds:
                with self.subTest(skill=skill, seed=seed):
                    actions, _, after, success = self.attempt(skill, seed, int(skill == "pancake" and seed == 2))
                    self.assertFalse(actions[0][0].flip_available)
                    self.assertTrue(any(0 < abs(cmd.roll) < 1 for _, cmd in actions))
                    self.assertTrue(success and after.flip_available and not after.me.grounded)

    def test_high_redirect_uses_a_neutral_jump_then_aims_the_shot(self):
        for seed in (12, 37):
            actions, task, _, success = self.attempt("redirect", seed)
            jump = next(cmd for _, cmd in actions if cmd.jump)
            self.assertEqual((jump.pitch, jump.roll, jump.yaw), (0., 0., 0.))
            self.assertTrue(success and task.approach.aligned)

    def test_ground_air_needs_a_real_pop_before_airborne_followup(self):
        for seed, variant in ((8, 0), (9, 1)):
            actions, task, _, success = self.attempt("ground_air", seed, variant)
            jump = next(i for i, (_, cmd) in enumerate(actions) if cmd.jump)
            self.assertGreater(jump, 5)
            self.assertTrue(task.first and task.lifted and task.count >= 1)
            self.assertEqual(success, task.count >= 2)
