"""Prevent accidental open-play chances from becoming free points."""
from itertools import combinations
from math import dist
from random import Random
import unittest

from arena import Controls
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
