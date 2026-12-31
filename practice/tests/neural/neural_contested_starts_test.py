"""Physical and symmetry checks for uncued competitive Academy starts."""
from math import dist, hypot
from random import Random
import unittest

import RocketSim as rs

from contested_starts import AREAS, reset
from match_guard import incoming, intercept
from match_outcomes import controlled, on_target
from neural_intercept import intercepts
from simulation import Simulation


class ContestedStarts(unittest.TestCase):
    def test_both_colors_receive_equivalent_valid_starts_in_every_mode(self):
        for size in (1, 2, 3):
            sim = Simulation(13, size, reference=True)
            for area in AREAS:
                if size == 1 and area == "passing":
                    with self.assertRaises(ValueError):
                        reset(sim, area, 0, 7)
                    continue
                for tier in (1, 4, 7):
                    with self.subTest(mode=size, area=area, tier=tier):
                        rows = []
                        for side in (0, 1):
                            sim._random = Random(601+tier)
                            reset(sim, area, side, tier)
                            frames = [sim.neural_frame(i ^ side) for i in range(size*2)]
                            f = frames[0]
                            self.assertEqual(f.kickoff, area == "kickoff")
                            self.assertEqual(f.scores, (0, 0))
                            self.assertFalse(any(row.touched or controlled(row) for row in frames))
                            self.assertFalse(on_target(f, side))
                            for i, row in enumerate(frames):
                                car = row.me
                                self.assertEqual(car.team, side ^ (i % 2))
                                self.assertTrue(car.grounded)
                                self.assertTrue(0 <= car.boost <= 100)
                                self.assertLess(hypot(*car.vel), 2300)
                                self.assertTrue(all(dist(car.pos, other.pos) > 400 for other in row.others))
                            rows.append([f.ball, f.velocity, *(row.me.pos for row in frames),
                                         *(row.me.vel for row in frames)])
                        for (x, y, z), (rx, ry, rz) in zip(*rows, strict=True):
                            self.assertLess(dist((x, y, z), (-rx, -ry, rz)), .002)

    def test_real_shots_require_active_save_and_have_time_for_a_block(self):
        sim = Simulation(8, 3)
        for seed in range(16):
            side = seed % 2
            sim.fresh_cars()
            sim._random = Random(seed)
            reset(sim, "defense", side, 1 + seed % 7)
            f = sim.neural_frame(side)
            path = incoming(f)
            self.assertTrue(path)
            self.assertLessEqual(intercept(f.me, path)[1], 105.)
            sim._arena.step(360)
            sim._observe()
            self.assertGreater(sim.frame(side).scores[1-side], 0)
            self.assertFalse(sim._cars[side].get_state().ball_hit_info.is_valid)

    def test_no_ground_solution_by_idling_or_holding_forward(self):
        sim = Simulation(10, 2)
        for area in ("challenge", "defense", "boost", "dribble", "shooting", "passing"):
            for seed in (10, 31):
                side = seed % 2
                for throttle, boost in ((0., False), (1., False), (1., True)):
                    with self.subTest(area=area, seed=seed, throttle=throttle, boost=boost):
                        sim.fresh_cars()
                        sim._random = Random(seed)
                        reset(sim, area, side, 7)
                        car = sim._cars[side]
                        car.set_controls(rs.CarControls(throttle=throttle, boost=boost))
                        sim._arena.step(360)
                        self.assertFalse(car.get_state().ball_hit_info.is_valid)
                        if area == "boost" and not throttle:
                            self.assertAlmostEqual(sim.frame(side).me.boost, car.get_state().boost, places=3)

    def test_varied_approaches_are_relevant_to_the_exercise(self):
        sim = Simulation(77, 3)
        for area in AREAS[1:]:
            points = set()
            for seed in range(12):
                side = seed % 2
                sim._random = Random(5883 + seed)
                reset(sim, area, side, 1 + seed % 7)
                f = sim.neural_frame(side)
                points.add(f.ball)
                hits = intercepts(f)
                lead = hits[f.me.id]
                rival = min(hits[c.id].time for c in f.others if c.team != side)
                if area == "aerial":
                    self.assertGreater(lead.point[2], 350.)
                    self.assertGreater(f.me.boost, 60.)
                if area == "boost":
                    self.assertLess(f.me.boost, 10.)
                    self.assertTrue(any(wait == 0 and hypot(x-f.me.pos[0], y-f.me.pos[1]) < 1020
                                        for x, y, _, wait in f.pads))
                if area in ("dribble", "boost"):
                    self.assertLessEqual(lead.time, rival)
                if area == "challenge":
                    self.assertLess(abs(lead.time - rival), .65)
                if area == "passing":
                    mate = sim.frame(side+2).me
                    self.assertLess(f.ball[0]*mate.pos[0], 0)
                    self.assertGreater((mate.pos[1]-f.ball[1])*f.me.direction, 400.)
            self.assertEqual(len(points), 12)

    def test_validation(self):
        sim = Simulation(3, 1)
        for args in (("fake", 0, 1), ("boost", 2, 3), ("challenge", 0, 8),
                     ("defense", 0, False), ("passing", 1, 5)):
            with self.assertRaises(ValueError):
                reset(sim, *args)


if __name__ == "__main__":
    unittest.main()
