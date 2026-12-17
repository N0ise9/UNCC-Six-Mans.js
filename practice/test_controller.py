from dataclasses import replace
from math import pi
import unittest

from arena import Car, Controls, Frame
from controller import Controller


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.driver = Controller()
        self.car = Car(0, 0, (0, -2000, 17), (0, 0, 0), pi / 2, 33)
        self.frame = Frame(0, self.car, (), (0, 0, 93), (0, 0, 0))

    def test_kickoff_and_boost_budget(self):
        go = self.driver.drive(self.frame, "challenge")
        self.assertTrue(go.boost)
        self.assertEqual(go.throttle, 1)
        self.assertEqual(go.steer, 0)
        empty = replace(self.frame, me=replace(self.car, boost=0))
        self.assertFalse(self.driver.drive(empty, "challenge").boost)

    def test_predicts_across_car_path_on_both_teams(self):
        for team, sign in [(0, 1), (1, -1)]:
            car = replace(self.car, team=team, pos=(0, -2000 * sign, 17), yaw=sign * pi / 2)
            still = replace(self.frame, me=car)
            future = replace(still, prediction=((1.7, (750, 0, 93)),))
            fallback = replace(still, velocity=(600, 0, 0))
            for frame in (future, fallback):
                self.assertLess(self.driver.drive(frame, "challenge").steer * sign, -0.4)

    def test_strike_approach_differs_from_immediate_challenge(self):
        car = replace(self.car, pos=(2048, -2560, 17), yaw=3 * pi / 4)
        frame = replace(self.frame, me=car)
        self.assertLess(self.driver.drive(frame, "challenge").steer, 0)
        self.assertGreater(self.driver.drive(frame, "strike").steer, 0)

    def test_drives_around_the_ball_when_a_hit_would_score_an_own_goal(self):
        car = replace(self.car, pos=(0, 750, 17), yaw=-pi / 2)
        for action in ("strike", "challenge", "control"):
            choice = self.driver.drive(replace(self.frame, me=car), action)
            self.assertFalse(choice.boost)
            self.assertGreater(abs(choice.steer), 0.5)

    def test_shadow_route_avoids_pushing_the_ball_into_our_goal(self):
        car = replace(self.car, pos=(0, 2000, 17), yaw=-pi / 2)
        choice = self.driver.drive(replace(self.frame, me=car), "shadow")
        self.assertFalse(choice.boost)
        self.assertGreater(abs(choice.steer), 0.5)

    def test_shot_direction_adapts_to_goalkeeper(self):
        defender = replace(self.car, id=1, team=1, pos=(350, 4500, 17))
        left = self.driver.drive(replace(self.frame, others=(defender,)), "strike")
        other = replace(defender, pos=(-350, 4500, 17))
        right = self.driver.drive(replace(self.frame, others=(other,)), "strike")
        self.assertLess(left.steer * right.steer, 0)

    def test_soft_touch_brakes_instead_of_flipping(self):
        car = replace(self.car, pos=(0, -380, 17), vel=(0, 1450, 0))
        choice = self.driver.drive(replace(self.frame, me=car), "control")
        self.assertLess(choice.throttle, 0)
        self.assertFalse(choice.jump or choice.boost)

    def test_holds_back_post_and_approaches_support_lane(self):
        car = replace(self.car, pos=(-650, -4650, 17))
        f = replace(self.frame, me=car, ball=(1800, 1300, 93))
        self.assertEqual(self.driver.drive(f, "cover").throttle, 0)
        self.assertGreater(self.driver.drive(f, "support").throttle, 0)
        self.assertGreater(self.driver.drive(f, "shadow").throttle, 0)

    def test_dodge_releases_between_jumps_even_at_sparse_steps(self):
        car = replace(self.car, pos=(0, -380, 17), vel=(0, 1450, 0))
        frame = replace(self.frame, me=car)
        self.assertTrue(self.driver.drive(frame, "challenge").jump)
        airborne = replace(frame, me=replace(car, grounded=False))
        self.assertFalse(self.driver.drive(replace(airborne, time=0.11), "challenge").jump)
        dodge = self.driver.drive(replace(airborne, time=0.17), "challenge")
        self.assertTrue(dodge.jump)
        self.assertLess(dodge.pitch, 0)
        self.driver.reset()
        self.assertFalse(self.driver.drive(replace(airborne, time=0.18), "challenge").jump)

    def test_elevated_ball_triggers_jump_when_aligned_only(self):
        car = replace(self.car, pos=(0, -530, 17), vel=(0, 1450, 0))
        frame = replace(self.frame, me=car, prediction=((0.3, (0, 0, 240)),))
        self.assertTrue(self.driver.drive(frame, "strike").jump)
        self.driver.reset()
        self.assertFalse(self.driver.drive(replace(frame, me=replace(car, yaw=0)), "strike").jump)

    def test_short_forecast_does_not_trigger_an_unreachable_dodge(self):
        moving = replace(self.car, vel=(0, 1450, 0))
        frame = replace(self.frame, me=moving, prediction=((0.1, (0, 0, 93)),))
        self.assertFalse(self.driver.drive(frame, "strike").jump)

    def test_air_recovery_and_demolition(self):
        tilted = replace(self.car, grounded=False, pitch=0.5, roll=-0.8)
        control = self.driver.drive(replace(self.frame, me=tilted), "strike")
        self.assertLess(control.pitch, 0)
        self.assertGreater(control.roll, 0)
        gone = replace(self.frame, me=replace(tilted, demolished=True))
        self.assertEqual(self.driver.drive(gone, "challenge"), Controls())


if __name__ == "__main__":
    unittest.main()
