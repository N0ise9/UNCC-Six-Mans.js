"""Off-ball fuel lessons must be earned by the car receiving the labels."""
from collections import Counter
from math import dist
from random import Random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from neural_features import INPUTS, V4_WIDTH, V5_WIDTH, WIDTH
from neural_coordination import support_lane
from neural_play import rotation
from neural_refuel import RefuelLessons, _Run, _cover, _trial
from simulation import Simulation


def check():
    pass


class Idle:
    def action_logits(self, observations):
        result = torch.zeros(len(observations), 8, 3)
        result[:, :5, 1] = 1
        return result


class RefuelTests(unittest.TestCase):
    def example(self, sim, size, slot, kind):
        for seed in range(48):
            run = _Run(size, slot, kind, (1 << 86) | seed)
            if _trial(sim, run, check, idle=True)[0] != "clear":
                continue
            result, path = _trial(sim, run, check)
            if result == "ready":
                return run, path
        self.fail("No verified route")

    def test_pickup_and_defensive_return_on_both_teams(self):
        for size in (2, 3):
            sim = Simulation(77, size, reference=True)
            for slot in (0, 2*size-1):
                for kind in ("corner", "mid", "small"):
                    with self.subTest(size=size, slot=slot, kind=kind):
                        run, path = self.example(sim, size, slot, kind)
                        start, finish = path[0][0].me, sim.frame(slot).me
                        self.assertGreaterEqual(finish.boost-start.boost, 7 if kind == "small" else 42)
                        self.assertTrue(any(c.steer for _, c in path))
                        self.assertTrue(all((f.ball[1]-f.me.pos[1])*f.me.direction > 0 for f, _ in path))
                        self.assertTrue(finish.grounded)
                        lane = _cover(sim, slot)
                        role = rotation(sim._frames[slot % 2::2])[slot//2]
                        self.assertIn(role, ("last", "second"))
                        self.assertEqual(lane, support_lane(sim.frame(slot), role)[:2])
                        pad, *_ = run.reset(sim)
                        self.assertLess(dist(finish.pos[:2], lane)+475, dist(pad, lane))
                        nearest = min((p for p in path[0][0].pads if p[2] == (kind != "small")),
                                      key=lambda p: dist(start.pos[:2], p[:2]))
                        self.assertEqual(nearest[:2], pad)

    def test_another_cars_pickup_or_immediate_threat_cannot_count(self):
        sim = Simulation(91, 3, reference=True)
        run, _ = self.example(sim, 3, 5, "corner")

        def wrong_seat(arena, car, boost_pad, data):
            data.add((-1, boost_pad.is_big, *boost_pad.get_pos().as_tuple()[:2]))

        with patch("neural_refuel._pickup", wrong_seat):
            self.assertEqual(_trial(sim, run, check)[0], "miss")
        with patch("neural_refuel.threat", return_value=.8):
            self.assertEqual(_trial(sim, run, check)[0], "miss")
        with patch("neural_refuel.rotation", return_value=["first"] * 3):
            self.assertEqual(_trial(sim, run, check)[0], "ineligible")
        with patch("neural_refuel._cover", side_effect=[_cover(sim, run.slot), None]):
            self.assertEqual(_trial(sim, run, check)[0], "miss")

    def test_student_success_and_passive_pickups_do_not_add_corrections(self):
        for outcomes, student in ((("ready", "clear"), 1), (("ready", "passive"), 0),
                                  (("miss", "ready", "passive"), 0), (("miss", "ready", "miss"), 0)):
            counts, lessons = Counter(), RefuelLessons()
            with patch("neural_refuel._trial", side_effect=[(r, []) for r in outcomes]):
                lessons.practice(Idle(), Random(5), counts, check)
            self.assertEqual(counts["refuel_attempts"], 1)
            self.assertEqual(counts["refuel_student"], student)
            self.assertFalse(lessons.paths)

    def test_padded_uncued_examples_with_only_observable_controls(self):
        rng, counts, lessons = Random(1234), Counter(), RefuelLessons()
        self.assertIsNone(lessons.sample(32, rng))
        for _ in range(24):
            lessons.practice(Idle(), rng, counts, check)
        self.assertGreaterEqual(len(lessons.paths), 8)
        self.assertEqual(counts["refuel_student"], 0)
        self.assertEqual(counts["refuel_verified"], len(lessons.paths))
        self.assertEqual(counts["refuel_big"], sum(r.kind != "small" for r in lessons.paths))
        n = counts["refuel_frames"] + 10
        x, y = lessons.sample(n, rng)
        self.assertEqual(x.shape, (n, INPUTS))
        self.assertEqual(y.shape, (n, 8))
        self.assertTrue(np.all(y[:, [2, 3, 4, 5, 7]] == -1))
        self.assertFalse(x.reshape(-1, WIDTH)[:, V4_WIDTH:V5_WIDTH].any())
        self.assertTrue((y[:, 6] == 1).any())
        padding = (y == -1).all(axis=1)
        self.assertEqual(padding.sum(), 10)
        self.assertFalse(x[padding].any())


if __name__ == "__main__":
    unittest.main()
