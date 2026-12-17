from dataclasses import replace
from math import pi
from unittest import TestCase

from arena import Car, Frame
from movement import forecast


class MovementTests(TestCase):
    def setUp(self):
        self.me = Car(0, 0, (0, -1800, 17), (0, 100, 0), pi / 2, 33)
        self.rival = Car(1, 1, (-1000, 0, 17), (1000, 0, 0), 0, 30)
        self.frame = Frame(1, self.me, (self.rival,), (0, 400, 93), (0, 0, 0))
        self.table = {"530": [50, 100]}

    def test_decision_copy_preserves_measurements_and_future_is_unused(self):
        marked = replace(self.frame, prediction=((1, (1000, -2100, 800)),))
        result = forecast(marked, self.table)
        self.assertEqual(result.others[0].vel, (1050, 100, 0))
        self.assertEqual(result.others, forecast(self.frame, self.table).others)
        self.assertEqual(marked.others[0].vel, (1000, 0, 0))
        self.assertIs(result.me, self.me)
        self.assertEqual(replace(result, others=marked.others), marked)

    def test_mirror_toward_ball_and_lead_using_observed_velocity(self):
        for frame in [replace(self.frame, ball=(0, -400, 93)),
                      replace(self.frame, velocity=(0, -2000, 0))]:
            self.assertEqual(forecast(frame, self.table).others[0].vel, (1050, -100, 0))

    def test_adjust_teammate_under_pressure_and_respect_cover_and_boost_bits(self):
        mate = replace(self.rival, id=2, team=0, boost=10)
        close = replace(self.me, pos=(0, 200, 17))
        far = replace(self.rival, id=3, pos=(0, -4150, 17))
        frame = replace(self.frame, me=close, others=(mate, self.rival, far))
        # 530 + closer teammate (8), nearby opponent (4), low boost (1).
        result = forecast(frame, {"543": [50, 100]})
        self.assertEqual(result.others[0].vel, (1050, 100, 0))
        self.assertEqual(result.others[1:], frame.others[1:])
        self.assertIs(forecast(frame, self.table), frame)

    def test_no_adjustment_for_incomplete_rosters_kickoffs_or_unreliable_motion(self):
        frames = [replace(self.frame, kickoff=True), replace(self.frame, others=(self.rival, self.rival))]
        for car in [replace(self.rival, grounded=False), replace(self.rival, demolished=True),
                    replace(self.rival, pos=(-1000, 0, 185)), replace(self.rival, vel=(1000, 0, 600))]:
            frames.append(replace(self.frame, others=(car,)))
        for frame in frames:
            self.assertIs(forecast(frame, self.table), frame)

    def test_skip_invalid_or_impossible_corrections(self):
        for value in [[], [0], [380, -150], [0, 401], [float("nan"), 1], ["50", 100]]:
            self.assertIs(forecast(self.frame, {"530": value}), self.frame)
        wall = replace(self.frame, ball=(3980, 400, 93),
                       others=(replace(self.rival, pos=(3050, 0, 17)),))
        self.assertIs(forecast(wall, self.table), wall)
        fast = replace(self.frame, others=(replace(self.rival, vel=(2290, 0, 0)),))
        self.assertIs(forecast(fast, {"1490": [50, 100]}), fast)
