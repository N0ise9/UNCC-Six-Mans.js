"""Replay geometry, verified outcomes and passing retain separate training windows."""
from collections import Counter
from itertools import chain
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Controls
from neural_features import V4_WIDTH, V5_WIDTH, WIDTH
from neural_play import Arena
from neural_pro_replay import Case, HORIZON
from neural_transfer import plan


TEACHER = dict(live={}, prior={}, replays={}, timing={})


def scene(size, height):
    cars = [dict(p=[(i//2-1)*1200, (1-2*(i%2))*-1800, 17], v=[0, 0, 0],
                 q=[0, 0, 0, 1], omega=[0, 0, 0], boost=47) for i in range(2*size)]
    return dict(source="pro", ball=[100, 200, height], ballVelocity=[0, 500, -40],
                ballSpin=[0, 0, 0], cars=cars)


def start(field, roll, *, ordinary=True, pro=True, focus=True, retained=True):
    cases = {"contest": (Case(scene(field.size, 117), 0, "contest"),)} if pro else {}
    levels = dict(transfer=plan(Counter()), retained_team_passes=retained)
    if focus:
        levels["match_focus"] = True
    # Only force the draw that selects the situation, leaving all other
    # decisions and simulator inputs to the seeded generator.
    draws = chain((roll,), iter(field.rng.random, None))
    with patch.object(field.rng, "random", side_effect=draws):
        field.reset(TEACHER, [scene(field.size, 711)] if ordinary else [], [], levels, pro_cases=cases)


class MatchFocusTests(TestCase):
    def test_all_bins_preserve_both_replay_sources_and_retained_passing(self):
        for size in (1, 2, 3):
            field = Arena(size, Random(8634), "situations")
            for percent in range(100):
                with self.subTest(size=size, percent=percent):
                    previous = field.stats[f"scene_{size}_starts"]
                    start(field, percent/100)
                    self.assertEqual(field.pro is not None, 63 <= percent < 71)
                    self.assertEqual(field.joint is not None, size > 1 and 90 <= percent < 99)
                    self.assertEqual(field.stats[f"scene_{size}_starts"] - previous, 71 <= percent < 80)
                    if field.pro:
                        self.assertEqual(field.length, HORIZON)
                        self.assertAlmostEqual(field.frame.ball[2], 117, places=3)
                    if 71 <= percent < 80:
                        self.assertEqual(field.length, 12 * 15)
                        self.assertEqual(len(field.learners), size)
                        self.assertAlmostEqual(field.frame.ball[2], 711, places=3)
                        self.assertIsNotNone(field.attack)
                        for row in field.observations():
                            for offset in (0, WIDTH):
                                self.assertFalse(row[offset+V4_WIDTH:offset+V5_WIDTH].any())
                        rewards, _, _ = field.act_team([Controls()] * size)
                        self.assertEqual(len(rewards), size)
            self.assertEqual(field.stats[f"scene_{size}_starts"], 9)

    def test_missing_banks_and_legacy_experiments_have_safe_fallbacks(self):
        for size in (2, 3):
            field = Arena(size, Random(557), "situations")
            start(field, .75, ordinary=False)
            self.assertIsNotNone(field.joint)
            start(field, .75, focus=False)
            self.assertIsNotNone(field.joint)
            start(field, .98, retained=False)
            self.assertIsNone(field.joint)
            self.assertEqual(field.stats[f"scene_{size}_starts"], 0)
            start(field, .65, pro=False)
            self.assertIsNone(field.pro)
            self.assertAlmostEqual(field.frame.ball[2], 711, places=3)
            self.assertEqual(field.stats[f"scene_{size}_starts"], 1)
