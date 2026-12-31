"""Movement reuse should follow the local contest, in game units."""
from math import sin, cos
from unittest import TestCase

import numpy as np

from match_moves import STATE, _nearby


def approach(x=0., y=0., yaw=1.4):
    # Use match_policy.read's team-relative axes. The ball is slightly to
    # the left of the line of travel and moving toward the car.
    c, s = cos(yaw), sin(yaw)
    row = np.zeros(STATE, np.float32)
    row[:13] = (x/4100., y/5200., 17/2050., 1250*c/2300., 1250*s/2300.,
                0., c, s, 0., 0., .50, 1., 1.)
    row[15:22] = ((720*c-180*s)/8200., (720*s+180*c)/10400., 78/2050.,
                  -780*c/6000., -780*s/6000., .01, .12)
    row[22:25] = ((x+440*c-180*s)/4100., (y+440*s+180*c)/5200., 95/2050.)
    return row


def rival(row, index, dx, dy, vx=0., vy=0.):
    at = 58+13*index
    row[at:at+7] = (1., dx/8200., dy/10400., 17/2050., vx/2300., vy/2300., 0.)


class RetrievalTests(TestCase):
    def test_translation_and_moderate_rotation_keep_a_local_approach(self):
        current = approach(-2450., 1850., 1.75)
        starts = np.array([approach(2250., -1800., 1.22)], np.float16).astype(np.float32)
        starts.flags.writeable = False
        self.assertEqual(_nearby(starts, current), 0)
        self.assertEqual(_nearby(starts, current), 0)
        self.assertIsNone(_nearby(starts[:0], current))

    def test_reject_incompatible_momentum_role_and_play_boundaries(self):
        current = approach()
        starts = current[None].copy()
        for name, ix, value in (("wheel", 11, 0.), ("flip", 12, 0.), ("danger", 27, 1.),
                                ("ball touch", 14, 1.), ("support", 26, .5), ("reverse", 4, -.5),
                                ("crossing", 15, .08), ("high", 17, .3), ("race", 25, -1.1),
                                ("rising", 20, .30), ("away", 19, .37), ("distant", 16, .4),
                                ("opposite rebound", 22, .25), ("air intercept", 24, .45),
                                ("wall", 0, .98), ("goal", 1, -.97)):
            with self.subTest(name):
                changed = current.copy()
                changed[ix] = value
                self.assertIsNone(_nearby(starts, changed))
        self.assertIsNone(_nearby(starts, approach(yaw=1.4+3.14)))

    def test_closest_projected_challenger_and_side_matter_across_all_seats(self):
        left, right, free = approach(), approach(), approach()
        rival(left, 0, -280, 220)
        rival(right, 2, 280, 220)
        rival(free, 1, 3100, 1100)
        starts = np.stack((free, right, left))
        starts.flags.writeable = False
        self.assertEqual(_nearby(starts, left), 2)
        self.assertIsNone(_nearby(starts[:2], left))
        left[58+11] = 1.  # Demolished cars cannot participate.
        self.assertEqual(_nearby(starts, left), 0)
        closing, exiting = approach(), approach()
        rival(closing, 1, 1060, 310, -2220, 0)
        rival(exiting, 1, 1060, 310, 2050, 0)
        self.assertEqual(_nearby(np.stack((exiting, closing)), closing), 1)

    def test_refresh_between_generations_and_allow_mutable_training_arrays(self):
        start = approach()
        rows = np.stack((start, start))
        self.assertEqual(_nearby(rows, start), 0)
        rows[0, 27] = 1.
        self.assertEqual(_nearby(rows, start), 1)
        rows.flags.writeable = False
        self.assertEqual(_nearby(rows, start), 1)
        fresh = rows[::-1].copy()
        fresh.flags.writeable = False
        self.assertEqual(_nearby(fresh, start), 0)
