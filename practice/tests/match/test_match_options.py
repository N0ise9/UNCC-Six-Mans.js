"""Versioned attacking options with an active keeper and a reachable winger."""
from collections import Counter
from dataclasses import replace
from math import pi
import unittest

import numpy as np

from arena import Car, Frame
from match_choices import choices, recorded_choice
from match_policy import INDEX
from match_rotation import Rotation


def scene(size, d=1, y=2801.):
    team = int(d < 0)
    me = Car(1, team, (0., (y-182.)*d, 17.), (0., 980.*d, 0.), d*pi/2, 30.)
    others = (
        Car(2, 1-team, (0., 4700.*d, 17.), (0., 0., 0.), -d*pi/2, 35.),
        Car(3, team, (-1850.*d, 3450.*d, 17.), (0., 20.*d, 0.), d*pi/2, 35.),
        Car(4, 1-team, (1980.*d, 4350.*d, 17.), (0., 0., 0.), -d*pi/2, 35.),
        Car(5, team, (0., 480.*d, 17.), (0., 0., 0.), d*pi/2, 35.),
        Car(6, 1-team, (2500.*d, 1050.*d, 17.), (0., 0., 0.), -d*pi/2, 35.))
    return Frame(.2, me, others[:2*size-1], (0., y*d, 93.), (25.*d, 760.*d, 0.),
                 touched=True, flip_available=True)


def choose(f, layout=14):
    role = None
    if len(f.others) > 1:
        role = Rotation().observe(f, False, Counter())[0].get(f.me.id)
    return choices(f, assignment=role, layout=layout)[:2]


class AttackingOptions(unittest.TestCase):
    def test_covered_shot_keeps_safe_carry_and_outlet_on_both_sides(self):
        for size in (1, 2, 3):
            for d in (1, -1):
                f = scene(size, d)
                old, _ = choose(f, 13)
                obs, plan = choose(f)
                self.assertLess(plan.features[1], 0)
                self.assertGreater(plan.features[7], 0)
                for key in ("ground_dribble", "control", "bounce_dribble"):
                    self.assertLess(old.bias[INDEX[key]], -100.)
                    self.assertGreater(obs.bias[INDEX[key]], -100.)
                    self.assertIsNotNone(plan.target(key))
                    self.assertIsNotNone(recorded_choice(f, None, key))
                self.assertEqual(obs.bias[INDEX["power_shot"]], old.bias[INDEX["power_shot"]])
                self.assertLess(old.bias[INDEX["pass_play"]], -100.)
                self.assertEqual(obs.bias[INDEX["pass_play"]] > -100., size > 1)
                self.assertEqual(recorded_choice(f, None, "pass_play") is not None, size > 1)

    def test_blocked_carry_allows_only_the_safe_outlet(self):
        obs, plan = choose(scene(3, y=3080.))
        self.assertLess(plan.features[7], 0)
        self.assertGreater(plan.features[19], 0)
        self.assertLess(obs.bias[INDEX["ground_dribble"]], -100.)
        self.assertGreater(obs.bias[INDEX["pass_play"]], -100.)

    def test_defender_in_passing_lane_does_not_block_safe_dribble(self):
        f = scene(2)
        cutter = replace(f.others[-1], pos=(-1100., 3190., 17.))
        f = replace(f, others=(*f.others[:2], cutter))
        obs, plan = choose(f)
        self.assertGreater(obs.race, .35)
        self.assertLess(plan.features[19], 0)
        self.assertLess(obs.bias[INDEX["pass_play"]], -100.)
        self.assertGreater(obs.bias[INDEX["ground_dribble"]], -100.)
        self.assertIsNone(recorded_choice(f, None, "pass_play"))

    def test_no_new_options_on_a_clear_shot_or_under_immediate_pressure(self):
        f = scene(3)
        clear = replace(f.others[0], pos=(3700., -2000., 17.))
        close = replace(f.others[0], pos=(0., 2990., 17.), vel=(0., -1300., 0.))
        free = replace(f, others=(clear, *f.others[1:]))
        pressed = replace(f, others=(close, *f.others[1:]))
        self.assertGreater(choose(free)[1].features[1], 0.)
        self.assertLess(choose(pressed)[0].race, .35)
        for unchanged in (free, pressed, replace(f, me=replace(f.me, grounded=False)),
                          scene(3, y=2799.), replace(f, kickoff=True)):
            np.testing.assert_array_equal(choose(unchanged)[0].bias, choose(unchanged, 13)[0].bias)
