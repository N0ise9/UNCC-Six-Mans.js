"""Guard the matched-shot denominator independently of any trained checkpoint."""
from dataclasses import replace
from math import pi
import unittest

from arena import Controls
from match_save_probe import compare, evaluate, scenarios, summarize


class Idle:
    def __init__(self, *_):
        pass

    def __call__(self, frames, reset):
        return [Controls()] * len(frames)

    def correct(self, frames, side, commands):
        pass


class ShotTests(unittest.TestCase):
    def test_each_scoring_path_is_identically_mirrored_and_reproducible(self):
        cases = scenarios(6, 47215)
        self.assertEqual(cases, scenarios(6, 47215))
        self.assertEqual([s.size for s in cases], [1, 1, 2, 2, 3, 3])
        for blue, orange in zip(cases[::2], cases[1::2]):
            self.assertEqual((blue.side, orange.side), (0, 1))
            self.assertEqual(blue.goal_tick, orange.goal_tick)
            self.assertAlmostEqual(blue.goal_height, orange.goal_height, places=2)
            self.assertEqual(orange.ball, (-blue.ball[0], -blue.ball[1], blue.ball[2]))
            self.assertEqual(orange.velocity, (-blue.velocity[0], -blue.velocity[1], blue.velocity[2]))
        rows = evaluate(cases, (), Idle)
        for row in rows:
            if not row.touched:
                self.assertTrue(row.conceded)
                self.assertLessEqual(abs(row.ticks-row.shot.goal_tick), 8)
            if row.saved:
                self.assertTrue(row.touched)
                self.assertFalse(row.conceded)
                self.assertGreaterEqual(row.ticks, row.shot.goal_tick+360)
        self.assertEqual(summarize(rows)["all"]["shots"], 6)
        self.assertEqual(compare(rows, rows)["gains"], 0)
        with self.assertRaises(ValueError):
            compare(rows, rows[::-1])

    def test_pre_contact_approaches_include_the_actual_shooter(self):
        cases = scenarios(6, 73245, approach=True)
        self.assertEqual(cases, scenarios(6, 73245, approach=True))
        for row in evaluate(cases, (), Idle):
            self.assertIsNotNone(row.shot.shooter)
            self.assertEqual(row.shot.velocity, (0., 0., 0.))
            self.assertTrue(row.conceded)
            self.assertLessEqual(abs(row.ticks-row.shot.goal_tick), 8)

    def test_touch_followed_by_goal_is_not_a_save(self):
        shot = scenarios(6, 47215)[0]
        # A glancing deflection delays the shot. A centered block keeps it out.
        cases = [replace(shot, defenders=((x, -4810., pi/2, 0., 25., 0.),)) for x in (-520., -410.)]
        late, block = evaluate(cases, (), Idle)
        self.assertTrue(late.touched and late.late and late.conceded)
        self.assertFalse(late.saved)
        self.assertGreater(late.ticks, shot.goal_tick+24)
        self.assertTrue(block.touched and block.saved)
        self.assertGreaterEqual(block.ticks, shot.goal_tick+360)
        self.assertEqual(summarize([late, block])["all"],
                         dict(shots=2, saves=1, touches=2, conceded=1, late=1))
