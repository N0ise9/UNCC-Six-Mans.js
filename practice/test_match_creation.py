"""Physical checks on possession starts, independent of trained checkpoints."""
from collections import Counter
from itertools import combinations
from math import dist
from random import Random
import unittest

from arena import Controls
from match_choices import choices
from match_creation import STARTS, start
from match_policy import INDEX, goal_lane
import match_rollout
from match_rotation import Rotation
from simulation import Simulation, _init_field, rs


class CreationTests(unittest.TestCase):
    def test_training_only_sets_up_a_carrier_and_live_team_options(self):
        self.assertTrue(set(STARTS).isdisjoint(match_rollout.STARTS + match_rollout.FINISHES))
        for size in (1, 2, 3):
            sim = Simulation(91, size)
            for kind in STARTS:
                wings = set()
                for i in range(12):
                    side = i % 2
                    with self.subTest(size=size, kind=kind, sample=i):
                        before = sim._arena.tick_count
                        start(sim, side, kind)
                        self.assertEqual(sim._arena.tick_count, before)
                        f = sim.neural_frame(side)
                        d = f.me.direction
                        x, y, _ = f.ball
                        wings.add(x*d > 0)
                        self.assertFalse(f.kickoff or f.touched or goal_lane(f, side))
                        self.assertEqual(f.scores, (0, 0))
                        self.assertEqual(d*y < 0, kind == "buildup")
                        self.assertEqual(abs(x) > 1800, kind == "wide_entry")
                        self.assertLess(d*y, 1800)  # well before a finishing start
                        cars = [f.me, *f.others]
                        self.assertEqual(len(cars), 2*size)
                        self.assertTrue(all(c.grounded and not c.demolished for c in cars))
                        points = [c.pos for c in cars] + [f.ball]
                        self.assertTrue(all(dist(a, b) > 350 for a, b in combinations(points, 2)))
                        roles, _ = Rotation().observe(f, False, Counter())
                        role = roles[f.me.id]
                        self.assertEqual(role.rank, 0)
                        self.assertGreater(role.advantage, 0.)
                        self.assertTrue(all((c.pos[1]-y)*d > 0 for c in cars if c.team != side))
                        if size > 1:
                            obs, plan, _ = choices(f, assignment=role)
                            self.assertIsNotNone(plan.target("pass_play"))
                            self.assertGreater(obs.bias[INDEX["pass_play"]], -100.)
                            self.assertTrue(any(c.pos[0]*x < 0 and c.team == side for c in f.others))
                        if size == 3:
                            self.assertTrue(any((c.pos[1]-y)*d < -1900 and c.team == side
                                                for c in f.others))
                self.assertEqual(wings, {False, True})

    def test_no_free_touch_or_goal_at_either_end(self):
        coast, drive, boost = Controls(), Controls(1.), Controls(1., boost=True)
        _init_field()
        empty = rs.Arena(rs.GameMode.SOCCAR)
        for size in (1, 2, 3):
            sim = Simulation(17, size)
            for number, kind in enumerate(STARTS):
                for side in (0, 1):
                    initial = None
                    for command, all_cars in ((coast, True), (drive, False), (boost, False),
                                              (drive, True), (boost, True)):
                        with self.subTest(size=size, side=side, kind=kind, command=command, all=all_cars):
                            sim.fresh_cars()
                            sim._random = Random((1 << 126)+size*30+2*number+side)
                            start(sim, side, kind)
                            f = sim.neural_frame(side)
                            if initial is None:
                                initial = f.ball, f.velocity, f.me.pos
                                empty.ball.set_state(sim._arena.ball.get_state())
                                empty.step(120*45)
                                self.assertEqual((empty.blue_score, empty.orange_score), (0, 0))
                            self.assertEqual((f.ball, f.velocity, f.me.pos), initial)
                            commands = [command if i == side or all_cars else coast for i in range(2*size)]
                            for _ in range(45):
                                self.assertFalse(sim.step_neural(*commands))
                                self.assertFalse(any(sim.frame(i).touched for i in range(len(commands))))

    def test_steering_still_wins_the_first_touch_against_active_defenders(self):
        for size in (1, 2, 3):
            sim = Simulation(90, size)
            for kind in STARTS:
                for side in (0, 1):
                    with self.subTest(size=size, kind=kind, side=side):
                        start(sim, side, kind)
                        teams = [match_rollout.Opponent("rush") for _ in range(2)]
                        commands = [None]*(2*size)
                        for tick in range(30):
                            frames = [sim.neural_frame(i) for i in range(2*size)]
                            for team, driver in enumerate(teams):
                                commands[team::2] = driver(frames[team::2], tick == 0)
                            self.assertFalse(sim.step_neural(*commands))
                            if any(sim.frame(i).touched for i in range(2*size)):
                                break
                        self.assertTrue(sim.frame(side).touched)


if __name__ == "__main__":
    unittest.main()
