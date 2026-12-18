from dataclasses import replace
from math import dist, pi
from random import Random
from types import SimpleNamespace
import unittest

import RocketSim as rs

from arena import Car, Controls, Frame
from neural_air import _Flight
from neural_specials import DEMOS, SKILLS, _Special, _pinched, demonstration, reset
from simulation import Simulation


class SpecialtyTests(unittest.TestCase):
    def drive(self, sim, slot, skill, level, seed, boost_at=None):
        size = len(sim._cars) // 2
        drill = reset(sim, size, slot, skill, Random(seed), level)
        before = sim.neural_frame(slot)
        self.assertGreater(dist(before.me.pos, before.ball), 190)
        self.assertFalse(before.touched)
        successes, reward = 0, 0.
        for i in range(55):
            commands = [Controls()] * (size * 2)
            commands[slot] = Controls(boost=boost_at is not None and i >= boost_at)
            done = sim.step_neural(*commands)
            after = sim.neural_frame(slot)
            value, ok = drill.step(sim, before, after, commands[slot], done)
            self.assertGreaterEqual(value, 0.)
            reward += value
            successes += int(ok)
            if done or drill.closed:
                self.assertEqual(drill.step(sim, before, after, commands[slot], done), (0., False))
                break
            before = after
        self.assertLessEqual(reward, 1.200001)
        self.assertLessEqual(successes, 1)
        return bool(successes)

    def test_real_physics(self):
        sim = Simulation(42)
        for skill in ("chip_shoot", "wall_pinch", "ceiling_pinch", "ground_pinch"):
            with self.subTest(skill=skill):
                self.assertTrue(self.drive(sim, 1, skill, 0., 17, 0))
        self.assertTrue(self.drive(sim, 0, "redirect", 0., 0, 4))

    def test_verified_examples_exist(self):
        sim = Simulation(42)
        for name, seed in zip(DEMOS, (75, 0, 4, 1, 3, 2, 0, 1, 2), strict=True):
            slot, rng = seed % 2, Random(seed)
            drill = reset(sim, 1, slot, name, rng, 0.)
            before = sim.neural_frame(slot)
            for action in demonstration(name, before, rng):
                commands = [Controls(), Controls()]
                commands[slot] = action
                done = sim.step_neural(*commands)
                after = sim.neural_frame(slot)
                _, ok = drill.step(sim, before, after, action, done)
                if drill.closed:
                    break
                before = after
            self.assertTrue(ok, name)
            if name.startswith("musty"):
                self.assertTrue(drill.departed)
                self.assertIsNotNone(drill.dodge)
            if name == "ground_air":
                self.assertEqual(drill.count, 2)

    def test_pace_a_real_bounce_dribble(self):
        sim = Simulation(42)
        drill = reset(sim, 1, 0, "bounce_dribble", Random(96), 0.)
        before = sim.neural_frame(0)
        for i in range(48):
            # Accelerate into the pop, coast while the ball rises, then
            # catch the return with a short burst of boost.
            controls = Controls(throttle=1 if i < 7 or i > 20 else 0, boost=17 <= i < 24)
            done = sim.step_neural(controls, Controls())
            after = sim.neural_frame(0)
            _, ok = drill.step(sim, before, after, controls, done)
            if drill.closed:
                break
            before = after
        self.assertTrue(ok)
        self.assertTrue(drill.bounced)

    def test_no_idle_success(self):
        for size in (1, 2, 3):
            sim = Simulation(3, size)
            for skill in SKILLS:
                for team in (0, 1):
                    self.assertFalse(self.drive(sim, 2 * size - 2 + team, skill, team, 6 + team))

    def setUp(self):
        self.state = SimpleNamespace(has_flipped=True, flip_rel_torque=rs.Vec(0, -1, 0),
                                     got_flip_reset=lambda: True)
        self.sim = SimpleNamespace(_cars=[SimpleNamespace(get_state=lambda: self.state), None],
                                   frame=lambda i: SimpleNamespace(touched=False))
        self.first = Frame(0., Car(1, 0, (0, 0, 17), (0, 850, 0), pi/2, 70),
                           (), (0, 245, 108), (0, 390, -280))

    def test_power_hit_away_from_surface_or_on_wrong_side_fails(self):
        hit = SimpleNamespace(is_valid=True, ball_pos=rs.Vec(3999, 0, 700),
                              relative_pos_on_ball=rs.Vec(-55, -60, 0))
        before = replace(self.first, me=replace(self.first.me, vel=(1100, 780, 0)))
        after = replace(before, velocity=(-300, 2400, 90))
        self.assertTrue(_pinched("kuxir", hit, before, after))
        hit.relative_pos_on_ball = rs.Vec(55, -60, 0)
        self.assertFalse(_pinched("kuxir", hit, before, after))
        hit.relative_pos_on_ball = rs.Vec(-55, -60, 0)
        hit.ball_pos = rs.Vec(3930, 0, 700)
        self.assertFalse(_pinched("wall_pinch", hit, before, after))

    def test_bounce_requires_an_intervening_floor_rebound(self):
        for real in (False, True):
            drill, before = _Special("bounce_dribble", 0), self.first
            for i, (y, z, vz, hit) in enumerate(((265, 98, 160, False), (295, 114, 330, True),
                                                (510, 115, -280, False), (556, 98, 160 if real else -30, False),
                                                (640, 122, 250, True))):
                car = replace(before.me, pos=(0, y - (130 if hit else 220), 17))
                after = replace(before, me=car, ball=(0, y, z), velocity=(0, 800, vz),
                                touched=hit, time=(i + 1)/15)
                _, ok = drill.step(self.sim, before, after, Controls(throttle=1), False)
                before = after
            self.assertEqual(ok, real)

    def test_musty_needs_source_surface_and_nose_down_backflip(self):
        for skill in ("musty_wall", "musty_ceiling"):
            for pitched in (True, False):
                drill = _Special(skill, 0)
                pos = (4079, 0, 900) if skill == "musty_wall" else (0, 0, 2031)
                source = replace(self.first, me=replace(self.first.me, pos=pos))
                car = replace(source.me, grounded=False, pitch=-1.35 if pitched else 0., roll=pi)
                setup = replace(source, time=1/15, me=car, flip_available=True,
                                ball=(pos[0], 260, pos[2]))
                strike = replace(setup, time=2/15, touched=True, flip_available=False,
                                 ball=(pos[0], 150, pos[2]), velocity=(0, 1500, 270))
                drill.step(self.sim, source, setup, Controls(jump=True), False)
                _, ok = drill.step(self.sim, setup, strike, Controls(jump=True, pitch=1), False)
                self.assertEqual(ok, pitched)

    def test_ground_air_needs_pop_then_two_separate_air_contacts(self):
        for separated in (False, True):
            drill = _Special("ground_air", 0)
            before = self.first
            for i, (height, hit) in enumerate(((107, False), (144, True), (240, False),
                                               (299, True), (358, False), (428, True))):
                gap = 120 if hit or (i == 4 and not separated) else 225
                car = replace(before.me, grounded=i < 2, pos=(0, i * 100 - gap, height - 90))
                after = replace(before, me=car, ball=(0, i * 100, height), velocity=(0, 840, 330),
                                touched=hit, time=(i + 1)/15)
                _, ok = drill.step(self.sim, before, after, Controls(boost=True), False)
                self.assertEqual(ok, separated and i == 5)
                before = after

    def test_chain_requires_two_resets_with_dodge_and_separation(self):
        for spend, native in ((True, True), (False, True), (True, False)):
            drill = _Special("chain_reset", 0)
            drill.flight = _Flight(0, "flip_reset")
            car = replace(self.first.me, pos=(0, 0, 650), grounded=False, roll=pi)
            before = replace(self.first, me=car, flip_available=False)
            total = 0.
            for i in range(6):
                hit = i in (1, 5)
                self.state.got_flip_reset = lambda: native or i < 5
                z = 755 if hit else 825 if i == 4 else 870
                after = replace(before, time=(i + 1)/15, ball=(0, 0, z),
                                touched=hit, flip_available=hit)
                reward, ok = drill.step(self.sim, before, after, Controls(jump=spend and i == 2), False)
                total += reward
                self.assertEqual(ok, spend and native and i == 5)
                if spend and i == 4:
                    self.assertGreater(reward, 0.)
                before = after
            self.assertAlmostEqual(total, 1.2 if spend and native else .86 if spend else .46)


if __name__ == "__main__":
    unittest.main()
