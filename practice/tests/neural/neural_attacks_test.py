from math import dist
from random import Random
import unittest

from arena import Controls
from neural_attacks import SKILLS, demonstration, reset
from simulation import Simulation


class AttackTests(unittest.TestCase):
    def test_dish_tracks_moving_pass_and_finishes_from_the_back_wall(self):
        from academy_audit import probe
        for level in (1, 7):
            result = probe("doomsee", level, 1242026, 9, candidates=1)
            self.assertEqual(result["passed"], 9)
            self.assertLessEqual(result["worst"], 2.)

    def test_dish_refines_off_target_goals_on_fast_crosses(self):
        from academy_audit import probe
        # Four of these nine starts scored but missed the two-degree
        # aim window when pitch was restricted to the coarse search.
        result = probe("doomsee", 7, 2026122807, 9, candidates=1)
        self.assertEqual(result["passed"], 9)
        self.assertLessEqual(result["worst"], 2.)

    def run_play(self, sim, slot, name, change=None, *, seed=1, level=0.):
        sim.fresh_cars()
        n = len(sim._cars)
        task = reset(sim, n // 2, slot, name, Random(seed), level)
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
                if name in ("air_roll_shot", "reverse_aerial", "ceiling_shot", "catch"):
                    self.assertTrue(touched)
                elif name in ("wall_shot", "power_shot", "flip_shot"):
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

    def test_power_shot_leads_rising_passes_and_offers_distinct_launches(self):
        from academy_episode import episode
        sim = Simulation(101)
        for slot in (0, 1):
            with self.subTest(slot=slot):
                # Full-speed crosses on both sides, using the native goal
                # validator with its full-difficulty 2,580 uu/s minimum.
                wins = [self.run_play(sim, slot, "power_shot", seed=i, level=1.)[0] for i in range(6)]
                self.assertGreaterEqual(sum(wins), 4)
        # The same rising pass allows all three launches to clear the bar.
        for variant, jumps in enumerate(([3, 4], [3, 4, 5, 7], [4, 5, 6, 8])):
            row = episode("power_shot", 1, 2, 1., variant=variant)
            self.assertTrue(row["success"])
            self.assertLess(row["error"], 2.)
            self.assertEqual([i for i, jump in enumerate(row["actions"][:, 5]) if jump], jumps)

    def test_power_shot_switches_launch_when_the_preferred_one_clips_the_bar(self):
        from unittest.mock import patch
        from academy_episode import episode
        from academy_finishing import refine

        def first_launch(frame, name, options):
            return refine(frame, name, options[:1])

        for seed, variant in ((3, 1), (0, 2)):
            with self.subTest(seed=seed, variant=variant):
                with patch("academy_finishing.refine", side_effect=first_launch):
                    high = episode("power_shot", 1, seed, 1., variant=variant)
                self.assertEqual(int(high["actions"][:, 5].sum()), 4)
                self.assertLess(high["error"], 2.)
                self.assertFalse(high["success"])
                self.assertEqual(high["progress"], 0.)
                clean = episode("power_shot", 1, seed, 1., variant=variant)
                self.assertTrue(clean["success"])
                self.assertLess(clean["error"], 2.)
                self.assertEqual(int(clean["actions"][:, 5].sum()), 2)

    def test_shots_need_active_aim_before_contact_on_both_sides(self):
        sim = Simulation(101)
        for seed in (0, 1, 3, 5):
            for slot in (0, 1):
                for name, blind in (
                    ("air_roll_shot", lambda i, _: Controls(1., roll=1 if i < 4 else -1)),
                    ("air_roll_shot", lambda i, _: Controls(1., roll=1 if i < 4 else -1, boost=True)),
                    ("wall_shot", lambda i, _: Controls(jump=i == 0)),
                    ("wall_shot", lambda i, _: Controls(1., jump=i == 2, boost=True)),
                    ("wall_shot", lambda i, _: Controls(1., jump=i in (0, 2), pitch=-1)),
                ):
                    self.assertFalse(self.run_play(sim, slot, name, blind, seed=seed)[0], (name, slot, seed))

    def test_flip_shot_requires_correcting_the_approach_before_takeoff(self):
        from drill_audit import EXTENDED, probe
        sim = Simulation(101)
        for seed in range(3):
            for level in (0., .5, 1.):
                for preset in ("flip", "flick", "spam"):
                    self.assertFalse(probe("flip_shot", 1, seed, level, EXTENDED[preset], arena=sim),
                                     (seed, level, preset))
        for slot in (0, 1):
            self.assertTrue(self.run_play(sim, slot, "flip_shot")[0])

    def test_catch_reads_the_drop_and_matches_speed_through_the_return(self):
        sim = Simulation(101)
        for seed in range(8):
            won, touched, _, _ = self.run_play(sim, 0, "catch", seed=seed)
            self.assertTrue(won and touched, seed)
            for pattern in (lambda i: i % 2 == 0, lambda i: i % 3 > 0):
                won, *_ = self.run_play(sim, 0, "catch", lambda i, _: Controls(throttle=int(pattern(i))), seed=seed)
                self.assertFalse(won, seed)
            won, _, paid, _ = self.run_play(sim, 0, "catch", lambda *_: Controls(handbrake=True), seed=seed)
            self.assertFalse(won)
            self.assertEqual(paid, 0.)

    def test_crossing_catches_match_lateral_speed_on_varied_drops(self):
        sim = Simulation(101)
        wins = [self.run_play(sim, seed % 2, "catch", seed=seed, level=.4)[0] for seed in range(16)]
        self.assertGreaterEqual(sum(wins), 12)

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
