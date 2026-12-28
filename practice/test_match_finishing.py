"""Prevent accidental open-play chances from becoming free points."""
from collections import Counter
from itertools import combinations
from math import dist
from random import Random
import unittest

from arena import Car, Controls, Frame
from match_finishing import FinishWindow
from match_outcomes import Outcomes
from match_policy import goal_lane
from match_rollout import FINISHES, finishing_start
from simulation import Simulation


class Finishing(unittest.TestCase):
    def test_starts_keep_all_players_clear_and_goal_requires_play(self):
        for size in (1, 2, 3):
            sim = Simulation(66219, size)
            for i in range(48):
                side = i % 2
                finishing_start(sim, side, FINISHES[i//2 % 2])
                f = sim.neural_frame(side)
                self.assertFalse(f.kickoff or goal_lane(f, side))
                self.assertLessEqual(f.velocity[1]*f.me.direction, 0.)
                points = [car.pos for car in (f.me, *f.others)] + [f.ball]
                self.assertTrue(all(dist(a, b) > 250 for a, b in combinations(points, 2)))

    def test_no_free_shot_by_coasting_or_holding_boost(self):
        sim = Simulation(7, 1)
        for start in FINISHES:
            for i in range(8):
                for control in (Controls(), Controls(throttle=1., boost=True)):
                    sim._random = Random((1 << 127)+i)
                    finishing_start(sim, i % 2, start)
                    commands = [Controls(), Controls()]
                    commands[i % 2] = control
                    for _ in range(45):
                        self.assertFalse(sim.step_neural(*commands))
                        self.assertFalse(sim.frame(i % 2).touched)


def field(y=2350, vy=0, touched=(), scores=(0, 0), kickoff=False):
    cars = [Car(i, i % 2, (2000, 0, 17), (0, 0, 0), 0, 0) for i in range(4)]
    return [Frame(0, car, (), (0, y, 93), (0, vy, 0), scores, car.id in touched, kickoff)
            for car in cars]


class FinishTests(unittest.TestCase):
    def play(self, steps, side=0):
        counts = Counter(finishingStarts=1)
        scorer, window = Outcomes(side), FinishWindow(side)
        before = field(2350*(1-2*side))
        for tick, after in steps:
            scorer.step(before, after, ("ground", "pass_play"), tick, counts)
            window.step(tick, before, after, counts)
            before = after
        goals, shots, touches = [counts["finishing"+k] for k in ("Goals", "Shots", "Touches")]
        self.assertTrue(0 <= goals <= shots <= touches <= 1)
        self.assertLessEqual(touches, counts["openTouches"])
        self.assertLessEqual(shots, counts["shots"])
        return touches, shots, goals

    def test_clean_contact_needs_an_impulse_and_direction(self):
        for hit in (field(2400, 80, (0,)), field(2280, -1800, (0,)),
                    field(2400, 1800, (0, 2)), field(2400, 1800, (0, 1))):
            self.assertEqual(self.play([(0, hit)]), (0, 0, 0))
        # A useful touch by the second player does not imply a shot.
        self.assertEqual(self.play([(0, field(2400, 600, (2,)))]), (1, 0, 0))

    def test_mirrored_strikes_score_once_per_start(self):
        for side in (0, 1):
            d = 1-2*side
            steps = [(1, field(2400*d, 1800*d, (side+2,))),
                     (5, field(2800*d, 1790*d)),
                     (25, field(5220*d, 1750*d, scores=(1-side, side))),
                     (40, field(5220*d, 1900*d, (side,), scores=(1-side, side)))]
            self.assertEqual(self.play(steps, side), (1, 1, 1))

    def test_save_preserves_verified_shot_and_ends_the_chance(self):
        # A save before 300 units of observed travel should not qualify.
        prefix = [(1, field(2400, 1800, (0,))), (3, field(2670, 1790))]
        self.assertEqual(self.play(prefix+[(4, field(2580, -900, (1,)))]), (1, 0, 0))
        prefix.append((4, field(2770, 1780)))
        # The previous step normally confirmed the shot already. The result
        # must survive a save, a subsequent rebound goal, or a deflected goal.
        self.assertEqual(self.play(prefix+[(5, field(2680, -900, (1,))),
                                           (19, field(5220, 1900, (0,), (1, 0)))]), (1, 1, 0))
        self.assertEqual(self.play(prefix+[(5, field(5220, 1800, (3,), (1, 0)))]), (1, 1, 0))

    def test_pre_save_frame_confirms_shot_before_closure(self):
        counts = Counter(finishingStarts=1)
        scorer, window = Outcomes(0), FinishWindow(0)
        for tick, before, after in (
            (1, field(), field(2400, 1800, (0,))),
            (5, field(2800, 1780), field(2770, -1200, (1,))),
        ):
            scorer.step(before, after, ("ground", "pass_play"), tick, counts)
            window.step(tick, before, after, counts)
            self.assertEqual(counts["finishingShots"], int(tick == 5))
        self.assertTrue(window.closed)
        self.assertEqual(counts["finishingGoals"], 0)

    def test_goal_restart_or_turnover_closes_before_any_new_shot(self):
        for stop in (field(2500, 500, (1,)), field(2400, 1800, (0, 3)),
                     field(0, 0, kickoff=True), field(-5220, -1800, scores=(0, 1)),
                     field(5220, 1400, scores=(1, 0))):
            self.assertEqual(self.play([(1, stop), (7, field(2400, 1800, (0,))),
                                        (34, field(5220, 1700, scores=(1, 0)))]), (0, 0, 0))

    def test_five_second_boundary_and_longer_game_shots(self):
        goal = field(5220, 1800, (2,), (1, 0))
        self.assertEqual(self.play([(74, goal)]), (1, 1, 1))
        self.assertEqual(self.play([(75, goal)]), (0, 0, 0))
        self.assertEqual(self.play([(73, field(2400, 1800, (0,))), (75, field(2800, 1780)),
                                    (96, field(5220, 1700, scores=(1, 0)))]), (1, 0, 0))
