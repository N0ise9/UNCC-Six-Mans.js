from math import dist
from random import Random
import unittest

from arena import Controls
from neural_attacks import SKILLS, demonstration, reset
from simulation import Simulation


class AttackTests(unittest.TestCase):
    def run_play(self, sim, slot, name, change=None):
        sim.fresh_cars()
        n = len(sim._cars)
        task = reset(sim, n // 2, slot, name, Random(1), 0.)
        before = sim.neural_frame(slot)
        moves = demonstration(name, before, Random(1))
        self.assertLessEqual(len(moves), 90)
        reward = 0.
        touched = False
        for tick, suggested in enumerate(moves):
            controls = [Controls()] * n
            if callable(suggested):
                suggested = suggested(before)
            command = change(tick, suggested) if change else suggested
            controls[slot] = command
            goal = sim.step_neural(*controls)
            after = sim.neural_frame(slot)
            touched |= after.touched
            value, won = task.step(sim, before, after, command, goal or tick + 1 == len(moves))
            self.assertGreaterEqual(value, 0.)
            reward += value
            self.assertLessEqual(reward, 1.2 + 1e-8)
            if won or goal:
                break
            before = after
        self.assertEqual(task.step(sim, before, after, command, True), (0., False))
        return won, touched, reward, after

    def test_verified_sequences_on_both_teams(self):
        for size in (1, 2, 3):
            sim = Simulation(101, size)
            for slot in (size * 2 - 2, size * 2 - 1):
                for name in SKILLS:
                    with self.subTest(slot=slot, skill=name):
                        won, touched, reward, end = self.run_play(sim, slot, name)
                        self.assertTrue(won)
                        self.assertAlmostEqual(reward, 1.2)
                        if name in ("diagonal_flip", "dodge"):
                            self.assertTrue(end.me.grounded)
                            self.assertFalse(touched)
                        else:
                            self.assertTrue(touched)
                            if name not in ("double_jump", "fast_aerial", "catch"):
                                self.assertEqual(end.scores[end.me.team], 1)

    def test_wrong_motion_or_generic_ball_contact_does_not_count(self):
        sim = Simulation(101)
        for name in SKILLS:
            with self.subTest(skill=name):
                won, touched, reward, _ = self.run_play(sim, 0, name, lambda i, c: Controls())
                self.assertFalse(won)
                self.assertLess(reward, 1.2)
                if name in ("air_roll_shot", "reverse_aerial", "flip_shot", "ceiling_shot", "catch"):
                    self.assertTrue(touched)
                elif name in ("wall_shot", "power_shot"):
                    self.assertFalse(touched)
        for name in ("diagonal_flip", "dodge"):
            # A forward flip has a similar launch and landing but no lateral dodge impulse.
            won, *_ = self.run_play(sim, 0, name, lambda i, c: Controls(1., jump=c.jump, pitch=-1 if i == 2 else 0))
            self.assertFalse(won)
        won, touched, _, end = self.run_play(sim, 0, "air_roll_shot", lambda i, c: Controls(boost=True))
        self.assertTrue(touched)
        self.assertEqual(end.scores[0], 1)
        self.assertFalse(won, "scoring without air roll cannot satisfy an air roll shot")

    def test_previously_prepared_shots_need_corrected_flight_and_takeoff(self):
        sim = Simulation(101)
        for name in ("reverse_aerial", "air_roll_shot", "power_shot", "wall_shot", "catch"):
            for fixed in (Controls(1.), Controls(1., boost=True), Controls(boost=True, roll=1.),
                          Controls(1., boost=True, jump=True)):
                with self.subTest(skill=name, inputs=fixed):
                    self.assertFalse(self.run_play(sim, 0, name, lambda *_: fixed)[0])
        # A short throttle pulse used to settle even a completely unattended rebound.
        self.assertFalse(self.run_play(sim, 0, "catch", lambda i, _: Controls(throttle=int(i < 2)))[0])

    def test_random_starts_and_invalid_requests(self):
        sim = Simulation(101, 3)
        for name in SKILLS:
            for slot in range(6):
                for level in (0., .5, 1.):
                    task = reset(sim, 3, slot, name, Random(slot), level)
                    before = sim.neural_frame(slot)
                    self.assertGreater(dist(before.me.pos, before.ball), 200)
                    for car in before.others:
                        self.assertGreater(dist(before.me.pos, car.pos), 180)
                    done = sim.step_neural(*([Controls()] * 6))
                    after = sim.neural_frame(slot)
                    self.assertFalse(after.touched)
                    self.assertFalse(task.step(sim, before, after, Controls(), done)[1])
        for args in ((3, 6, "catch", 1.), (2, 0, "dodge", 1.), (3, 1, "fake", 0.), (3, 2, "catch", 1.1)):
            with self.assertRaises(ValueError):
                size, slot, name, level = args
                reset(sim, size, slot, name, Random(1), level)


if __name__ == "__main__":
    unittest.main()
