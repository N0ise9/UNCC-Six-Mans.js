from dataclasses import replace
from math import atan2, degrees, dist
from random import Random
import unittest

from arena import Controls
from neural_movement import SKILLS, demonstration, reset
from simulation import Simulation


class MovementTests(unittest.TestCase):
    def run_drive(self, sim, name, slot, seed, level=.1, change=None):
        rng = Random(seed)
        size = len(sim._cars) // 2
        drill = reset(sim, size, slot, name, rng, level)
        before = sim.neural_frame(slot)
        self.assertGreater(dist(before.me.pos, before.ball), 600)
        self.assertEqual(before.flip_available, name != "air_control")
        # Keep the control samples independent of randomized teammate starts.
        plan = demonstration(name, before, Random(8 if slot % 2 == 0 else 17))
        commands = [Controls()] * (2 * size)
        paid, successes = 0., 0
        for i, cmd in enumerate(plan):
            if callable(cmd):
                cmd = cmd(before)
            commands[slot] = change(i, cmd) if change else cmd
            done = sim.step_neural(*commands)
            after = sim.neural_frame(slot)
            reward, ok = drill.step(sim, before, after, commands[slot], done)
            self.assertGreaterEqual(reward, 0.)
            paid += reward
            successes += int(ok)
            if ok:
                if name == "air_control":
                    self.assertTrue(after.touched)
                    self.assertFalse(after.me.grounded)
                else:
                    self.assertTrue(after.me.grounded)
                    self.assertGreater(after.me.vel[1] * after.me.direction, 750)
            before = after
            if done:
                break
        self.assertLessEqual(paid, 1.200001)
        self.assertLessEqual(successes, 1)
        return bool(successes)

    def test_actual_control_sequences_work_from_both_teams(self):
        for size in (1, 2, 3):
            sim = Simulation(3, size)
            for name in SKILLS:
                for team in (0, 1):
                    with self.subTest(size=size, name=name, team=team):
                        self.assertTrue(self.run_drive(sim, name, size * 2 - 2 + team, 16 + team))

    def test_idle_car_or_straight_boost_is_not_a_maneuver(self):
        sim = Simulation(2, 3)
        for name in SKILLS:
            for slot in range(6):
                for level in (0., 1.):
                    self.assertFalse(self.run_drive(sim, name, slot, slot, level,
                                                     lambda i, c: Controls(boost=bool(slot % 2))))

    def test_speed_flip_holds_the_exit_on_both_diagonals_and_teams(self):
        sim = Simulation(1)
        for slot in (0, 1):
            for level in (0., .4, .7, 1.):
                directions = set()
                for seed in (1, 2, 6, 71):
                    sim.fresh_cars()
                    drill = reset(sim, 1, slot, "speed_flip", Random(seed), level)
                    before = sim.neural_frame(slot)
                    plan = demonstration("speed_flip", before, Random(seed))
                    controls = [Controls(), Controls()]
                    for step in plan:
                        cmd = step(before) if callable(step) else step
                        if cmd.jump and cmd.yaw:
                            directions.add(1 if cmd.yaw > 0 else -1)
                        controls[slot] = cmd
                        done = sim.step_neural(*controls)
                        after = sim.neural_frame(slot)
                        _, ok = drill.step(sim, before, after, cmd, done)
                        if drill.stable >= 2:
                            vx, vy, _ = after.me.vel
                            self.assertLessEqual(abs(degrees(atan2(vx, after.me.direction*vy))), 2.)
                        before = after
                        if drill.closed:
                            break
                    self.assertTrue(ok)
                    self.assertEqual(drill.stable, 7)
                self.assertEqual(directions, {-1, 1})

    def test_instructor_handles_varied_entries_without_lucky_timing(self):
        sim = Simulation(21)
        for name in SKILLS:
            with self.subTest(skill=name):
                successes = 0
                for seed in range(16):
                    sim.fresh_cars()
                    successes += self.run_drive(sim, name, seed % 2, seed, level=.5)
                self.assertGreaterEqual(successes, 14)

    def test_omit_or_mistime_the_key_input(self):
        sim = Simulation(4)
        for name, change in (
                ("speed_flip", lambda i, c: replace(c, boost=False)),
                ("speed_flip", lambda i, c: replace(c, yaw=0.)),
                ("speed_flip", lambda i, c: replace(c, pitch=0.) if i > 2 else c),
                ("half_flip", lambda i, c: replace(c, pitch=0.) if i > 2 else c),
                ("half_flip", lambda i, c: replace(c, jump=i == 0)),
                ("wave_dash", lambda i, c: replace(c, pitch=min(0, c.pitch))),
                ("wave_dash", lambda i, c: Controls(jump=i == 1, pitch=-1 if i == 1 else 0)),
                ("air_control", lambda i, c: replace(c, roll=0.))):
            with self.subTest(name=name):
                self.assertFalse(self.run_drive(sim, name, 0, 16, change=change))


if __name__ == "__main__":
    unittest.main()
