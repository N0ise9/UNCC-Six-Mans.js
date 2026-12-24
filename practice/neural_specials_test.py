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
    def test_redirect_turns_into_a_fast_cross_and_scores_a_clean_goal(self):
        from academy_audit import probe
        for level in (6, 7):
            result = probe("redirect", level, 194527, 9, candidates=1)
            self.assertGreaterEqual(result["passed"], 8, result)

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

    def test_previously_pre_aligned_shots_fail_without_aiming(self):
        sim = Simulation(42)
        for skill in ("chip_shoot", "wall_pinch", "ceiling_pinch", "ground_pinch"):
            with self.subTest(skill=skill):
                self.assertFalse(self.drive(sim, 1, skill, 0., 17, 0))
        self.assertFalse(self.drive(sim, 0, "redirect", 0., 0, 4))

    def test_mirrored_aim_and_release_not_just_a_tap_or_wiggle(self):
        sim = Simulation(42)
        for name, seed in zip(("chip_shoot", "wall_pinch", "ceiling_pinch", "ground_pinch", "redirect"),
                              (0, 1, 3, 2, 4)):
            for mistake in ("reverse", "tap", "wiggle"):
                rng = Random(seed)
                slot = seed % 2
                sim.fresh_cars()
                task = reset(sim, 1, slot, name, rng, 0.)
                before = sim.neural_frame(slot)
                for i, proposed in enumerate(demonstration(name, before, rng)):
                    if callable(proposed):
                        proposed = proposed(before)
                    action = replace(proposed, yaw=-proposed.yaw, steer=-proposed.steer)
                    if mistake == "tap":
                        action = Controls(roll=int(i == 0), throttle=int(i == 0))
                    elif mistake == "wiggle":
                        turn = 1 if i % 2 else -1
                        action = Controls(throttle=1, yaw=turn, steer=turn)
                    actions = [Controls(), Controls()]
                    actions[slot] = action
                    done = sim.step_neural(*actions)
                    after = sim.neural_frame(slot)
                    _, ok = task.step(sim, before, after, action, done)
                    self.assertFalse(ok, (name, mistake))
                    if done or task.closed:
                        break
                    before = after

    def test_verified_examples_exist(self):
        sim = Simulation(42)
        for name, seed in zip(DEMOS, (75, 0, 4, 1, 3, 2, 0, 2, 4, 20, 20), strict=True):
            slot, rng = seed % 2, Random(seed)
            sim.fresh_cars()
            drill = reset(sim, 1, slot, name, rng, 0.)
            before = sim.neural_frame(slot)
            for action in demonstration(name, before, rng):
                if callable(action):
                    action = action(before)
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
            if name == "chain_reset":
                self.assertEqual(drill.count, 2)
                self.assertIsNotNone(drill.dodge)
                self.assertTrue(sim._cars[slot].get_state().got_flip_reset())
            if name == "kuxir":
                self.assertLess(drill.strike_at, after.time)
                self.assertEqual(after.scores[slot % 2], 1)

    def test_kuxir_alternates_score_from_both_walls_and_teams(self):
        sim = Simulation(42)
        finishes = set()
        for seed in (0, 2, 15, 41):
            slot = seed % 2
            for variant in (1, 2):
                sim.fresh_cars()
                task = reset(sim, 1, slot, "kuxir", Random(seed), .1)
                before = sim.neural_frame(slot)
                right = before.me.pos[0] > 0
                for action in demonstration("kuxir", before, Random(seed), variant=variant):
                    commands = [Controls(), Controls()]
                    commands[slot] = action
                    done = sim.step_neural(*commands)
                    after = sim.neural_frame(slot)
                    _, won = task.step(sim, before, after, action, done)
                    if won:
                        self.assertLess(task.strike_at, after.time)
                        self.assertEqual(after.scores[slot], 1)
                        finishes.add((slot, right, variant))
                    if task.closed or done:
                        break
                    before = after
        self.assertEqual(len(finishes), 8)

    def test_chain_and_kuxir_demonstrations_reach_specialist_training(self):
        from neural_examples import Examples
        examples = Examples(78)
        for name in ("kuxir", "chain_reset"):
            self.assertTrue(any(examples.specialist(name) for _ in range(64)), name)
            self.assertTrue(examples.specialists.get(name))

    def test_musty_alternates_reach_moving_targets_after_a_backflip(self):
        sim = Simulation(42)
        for name in ("musty_ceiling", "musty_wall"):
            finishes = 0
            for seed in range(16):
                sim.fresh_cars()
                task = reset(sim, 1, 0, name, Random(seed), .12 + .01 * seed)
                before = sim.neural_frame(0)
                for action in demonstration(name, before, Random(seed), variant=1):
                    done = sim.step_neural(action, Controls())
                    after = sim.neural_frame(0)
                    _, won = task.step(sim, before, after, action, done)
                    if won:
                        self.assertTrue(task.departed and after.touched)
                        self.assertIsNotNone(task.dodge)
                        finishes += 1
                    if task.closed or done:
                        break
                    before = after
            self.assertGreaterEqual(finishes, 8, name)

    def test_adaptive_proposals_follow_the_balls_actual_drop(self):
        sim = Simulation(42)
        for name in ("chip_shoot", "bounce_dribble"):
            finishes = 0
            for seed in range(16):
                sim.fresh_cars()
                drill = reset(sim, 1, 0, name, Random(seed), .4)
                before = sim.neural_frame(0)
                for follow in demonstration(name, before, Random(seed)):
                    command = follow(before)
                    done = sim.step_neural(command, Controls())
                    after = sim.neural_frame(0)
                    _, won = drill.step(sim, before, after, command, done)
                    if won:
                        self.assertTrue(drill.follow and after.touched)
                        finishes += 1
                    if drill.closed or done:
                        break
                    before = after
            self.assertGreaterEqual(finishes, 9, name)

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
                                     got_flip_reset=lambda: True, wheels_with_contact=(False,) * 4)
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

    def test_passive_ceiling_drop_does_not_earn_a_musty_milestone(self):
        from neural_drills import Attempt
        sim = Simulation(42)
        task = reset(sim, 1, 0, "musty_ceiling", Random(0), 0.)
        drill = Attempt(task, "musty_ceiling", 1)
        before = sim.neural_frame(0)
        for _ in range(8):
            command = Controls(handbrake=True)
            done = sim.step_neural(command, Controls())
            after = sim.neural_frame(0)
            self.assertEqual(drill.step(sim, before, after, command, done), (0., False))
            before = after
        self.assertFalse(after.me.grounded)
        self.assertEqual(drill.reached, 0)

    def test_ground_air_needs_pop_then_two_separate_air_contacts(self):
        for separated in (False, True):
            drill = _Special("ground_air", 0)
            before = self.first
            for i, (height, hit) in enumerate(((107, False), (144, True), (240, False),
                                               (299, True), (358, False), (428, True))):
                gap = 120 if hit or (i == 4 and not separated) else 225
                car = replace(before.me, grounded=i < 2, pos=(0, i * 100 - gap, height - 90),
                              boost=70 - i, pitch=.5 if i >= 2 else 0.)
                after = replace(before, me=car, ball=(0, i * 100, height), velocity=(0, 840, 330),
                                touched=hit, time=(i + 1)/15)
                _, ok = drill.step(self.sim, before, after, Controls(boost=True, jump=i == 2), False)
                self.assertEqual(ok, separated and i == 5)
                before = after

    def test_chain_requires_two_resets_with_dodge_and_separation(self):
        for spend, native in ((True, True), (False, True), (True, False)):
            drill = _Special("chain_reset", 0)
            drill.flight = _Flight(0, "flip_reset")
            car = replace(self.first.me, pos=(0, 0, 650), grounded=False, roll=2.)
            before = replace(self.first, me=car, flip_available=False)
            total = 0.
            for i in range(6):
                hit = i in (1, 5)
                self.state.got_flip_reset = lambda: native or i < 5
                z = 755 if hit else 825 if i == 4 else 850
                car = replace(car, roll=2. if i in (2, 3) else pi)
                after = replace(before, me=car, time=(i + 1)/15, ball=(0, 0, z),
                                touched=hit, flip_available=hit)
                command = Controls(jump=spend and i == 2, roll=int(i in (0, 4)))
                reward, ok = drill.step(self.sim, before, after, command, False)
                total += reward
                self.assertEqual(ok, spend and native and i == 5)
                if spend and i == 4:
                    self.assertGreater(reward, 0.)
                before = after
            self.assertAlmostEqual(total, 1.2 if spend and native else .86 if spend else .46)


if __name__ == "__main__":
    unittest.main()
