"""Team-relative boost observations with the same world pad order on both sides."""
from dataclasses import replace
from math import pi
from unittest import TestCase

import numpy as np

from arena import Car, Frame
from neural_coordination import nearest_pads, recovery_pad
from neural_features import observe


def _frame(team, pads):
    d = 1 - 2*team
    me = Car(1, team, (0., 0., 17.), (0., -900*d, 0.), -d*pi/2, 5.)
    return Frame(0., me, (), (0., 1600*d, 93.), (0., 0., 0.), pads=pads)


class ReflectionTests(TestCase):
    def test_equal_pads_use_team_axes_for_both_features_and_routes(self):
        pads = ((-512, 0, False, 0.), (512, 0, False, 0.),
                (0, -3072, True, 0.), (0, 3072, True, 0.))
        blue = observe(_frame(0, pads))
        np.testing.assert_allclose(blue[133:141], [512/5200, 0, 0, 1, 0, 3072/5200, 0, 1])
        for team in (0, 1):
            for order in (pads, pads[::-1]):
                np.testing.assert_allclose(observe(_frame(team, order)), blue, atol=1e-6)

    def test_distance_precedes_availability_then_shortest_cooldown(self):
        pads = ((512, 0, False, 1.), (-512, 0, False, 0.),
                (2048, 0, True, 6.), (-2048, 0, True, 3.), (2200, 0, True, 0.))
        for team in (0, 1):
            for order in (pads, pads[::-1]):
                self.assertEqual(nearest_pads(_frame(team, order)), [pads[1], pads[3]])

    def test_recovery_teacher_follows_visible_active_pad(self):
        for team in (0, 1):
            d = 1 - 2*team
            pads = ((120*d, -600*d, False, 1.), (-120*d, -600*d, False, 0.))
            frame = _frame(team, pads)
            lane = (0., -2000*d, 0.)
            self.assertEqual(recovery_pad(frame, lane)[0], pads[1][:2])
            np.testing.assert_allclose(observe(frame)[133:137], [-120/5200, -600/5200, 0, 1])
            empty = replace(frame, pads=())
            np.testing.assert_array_equal(observe(empty)[133:141], 0.)
            self.assertIsNone(recovery_pad(empty, lane))
