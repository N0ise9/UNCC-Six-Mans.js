from math import pi
from unittest import TestCase

import numpy as np

from arena import Car, Frame
from neural_features import observe
from neural_verify import GroundVerifier, _decode


def observation(x=400, gap=900, speed=1000, lateral=0, team=0):
    d = 1 if team == 0 else -1
    car = Car(0, team, (0, -1000 * d, 17), (0, speed * d, 0), d * pi / 2, 40)
    opponent = Car(1, 1 - team, (2400 * d, 3000 * d, 17), (0, 0, 0), -d * pi / 2, 40)
    frame = Frame(0, car, (opponent,), (x * d, (gap - 1000) * d, 93),
                  (lateral * d, 0, 0), spin=(0, 0, 0))
    return np.concatenate((observe(frame), observe(frame)))


class VerificationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = GroundVerifier()

    def test_real_contact_direction_on_both_sides_and_teams(self):
        for team in (0, 1):
            for direction in (-1, 1):
                row = observation(400 * direction, team=team)
                before = row.copy()
                toward, away = (-direction, False), (direction, False)
                self.assertTrue(self.check.verify(row, toward, away))
                self.assertFalse(self.check.verify(row, away, toward))
                np.testing.assert_array_equal(row, before)

    def test_leads_moving_ball_and_rejects_glancing_or_unclear_touches(self):
        toward, away = (-1, False), (1, False)
        self.assertTrue(self.check.verify(observation(0, 850, 700, 650), toward, away))
        self.assertFalse(self.check.verify(observation(300, 600, 1600), toward, away))
        self.assertFalse(self.check.verify(observation(0), toward, away))
        self.assertFalse(self.check.verify(observation(0, 2450, 400), toward, away))
        self.assertFalse(self.check.verify(observation(), toward, toward))

    def test_boost_is_spent_only_from_the_recorded_budget(self):
        row = observation(0, 1400, 1400)
        self.assertTrue(self.check.verify(row, (0, True), (0, False)))
        self.assertFalse(self.check.verify(row, (0, False), (0, True)))
        self.assertTrue(all(not pad.get_state().is_active for pad in self.check._pads))
        row[34] = 0
        self.assertFalse(self.check.verify(row, (0, True), (0, False)))

    def test_motion_and_spin_are_reconstructed_in_native_units(self):
        row = observation()
        row[15:18] = [.25, .5, -.25]
        row[33] = .25
        car, ball, traffic = _decode(row)
        np.testing.assert_allclose(car.pos.as_tuple(), (0, -1000, 17))
        np.testing.assert_allclose(ball.pos.as_tuple(), (400, -100, 93), atol=.001)
        self.assertEqual(car.ang_vel.z, 1.5)
        self.assertEqual(ball.ang_vel.as_tuple(), (1.5, 3, -1.5))
        np.testing.assert_allclose(traffic[0], (2400, 3000, 0, 0), atol=.001)

    def test_previous_turn_or_boost_cannot_change_the_next_pair(self):
        state = _decode(observation())
        result = self.check._trial(state, (-1, False))
        self.check._trial(_decode(observation(-200, 780)), (1, True))
        self.assertEqual(self.check._trial(state, (-1, False)), result)

    def test_rejects_unobserved_or_contested_conditions(self):
        for field, value in ((3, 1), (8, 1), (11, .1), (19, .8), (21, .05), (22, .6),
                             (23, -.6), (24, .1), (30, 0), (35, 0), (36, 1), (37, 0),
                             (12, np.nan), (34, np.inf)):
            row = observation()
            row[field] = value
            self.assertFalse(self.check.verify(row, (-1, False), (1, False)))
        for slot in (38, 76):
            row = observation()
            row[slot+18] = 1
            row[slot:slot+3] = row[9:12]
            self.assertFalse(self.check.verify(row, (-1, False), (1, False)))
        self.assertFalse(self.check.verify(observation()[:-1], (-1, False), (1, False)))
        self.assertFalse(self.check.verify(observation(), (2, False), (1, False)))
