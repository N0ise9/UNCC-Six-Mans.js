"""Open-ground acceleration must preserve possession and emergency controls."""
from dataclasses import replace
from math import pi
import unittest

from arena import Car, Controls, Frame
from match_execution import AXES, PACE, STEER
from match_skills import _accelerate
from tests.match.test_match_kickoff import motor


def lane():
    car = Car(1, 0, (-2500., 0., 17.), (1000., 0., 0.), 0., 44.)
    return Frame(1., car, (), (-750., 0., 93.), (0., 0., 0.), flip_available=True)


class AccelerateTests(unittest.TestCase):
    def test_race_accelerates_without_overwriting_direction_or_wasting_boost(self):
        f = lane()
        base = Controls(.2, -.13, .24, .05, -.2)
        for speed, fuel, burn in ((0., 40., True), (1100., 6., True),
                                  (1100., 0., False), (2250., 30., False)):
            with self.subTest(speed=speed, fuel=fuel):
                me = replace(f.me, vel=(speed, 0., 0.), boost=fuel)
                action = _accelerate(replace(f, me=me), "boost", f.ball, base, False)
                self.assertEqual(action, replace(base, throttle=1., boost=burn))

    def test_support_braking_distance_reserve_and_long_rotation(self):
        f = lane()
        slow = replace(f, me=replace(f.me, boost=8.))
        fast = replace(f, me=replace(f.me, vel=(2000., 0., 0.)))
        brake = Controls(-.7, .1)
        # No automatic burst when the support target is lateral.
        point = (-1500., 0., 0.)
        self.assertEqual(_accelerate(f, "speed", f.ball, brake, False), brake)
        self.assertEqual(_accelerate(fast, "positioning", point, brake, True), brake)
        self.assertEqual(_accelerate(slow, "positioning", point, brake, True), brake)
        self.assertTrue(_accelerate(slow, "small_pads", point, brake, True).boost)
        retreat = replace(slow, me=replace(slow.me, vel=(0., -1000., 0.), yaw=-pi/2))
        self.assertTrue(_accelerate(retreat, "defense", (-2500., -3500., 0.), brake, True).boost)

    def test_crossing_cars_and_turns_keep_original_controls(self):
        f = lane()
        base = Controls(-.25, .34)
        crossing = Car(2, 1, (-2090., 730., 17.), (0., -1800., 0.), -pi/2, 25.)
        for team in (0, 1):
            blocked = replace(f, others=(replace(crossing, team=team),))
            self.assertEqual(_accelerate(blocked, "boost", f.ball, base, False), base)
        cleared = replace(f, others=(replace(crossing, demolished=True),))
        self.assertTrue(_accelerate(cleared, "boost", f.ball, base, False).boost)
        for me in (replace(f.me, yaw=.75), replace(f.me, vel=(900., 920., 0.)),
                   replace(f.me, angular=(0., 0., 2.7)), replace(f.me, grounded=False)):
            self.assertEqual(_accelerate(replace(f, me=me), "boost", f.ball, base, False), base)

    def test_keep_soft_touches_aerial_setups_and_button_edges(self):
        f = lane()
        base = Controls(.17, -.13)
        for key in ("control", "catch", "ground_dribble", "bounce_dribble", "pacing",
                    "fake_challenge", "avoid_demo", "aerial", "recovery"):
            with self.subTest(key=key):
                self.assertEqual(_accelerate(f, key, f.ball, base, False), base)
        for changed in (replace(f, kickoff=True), replace(f, touched=True),
                        replace(f, ball=(-2150., 0., 93.))):
            self.assertEqual(_accelerate(changed, "small_pads", f.ball, base, False), base)
        for action in (replace(base, jump=True), replace(base, handbrake=True)):
            self.assertEqual(_accelerate(f, "small_pads", f.ball, action, False), action)

    def test_acceleration_follows_adjustment_on_decision_and_physics_ticks(self):
        f = lane()
        adjustment = [0.]*AXES
        adjustment[PACE], adjustment[STEER] = -1., .5
        m = motor()
        first = m.act(f, "small_pads", target=f.ball, adjustment=adjustment, precise=True, possession=True)
        self.assertTrue(first.boost)
        self.assertAlmostEqual(first.throttle, .72)
        self.assertAlmostEqual(first.steer, m.base.steer+.08)
        next_frame = replace(f, time=f.time+1/120)
        self.assertEqual(m.refine(next_frame), first)
        self.assertFalse(m.refine(replace(next_frame, touched=True)).boost)

    def test_correct_leaves_urgent_and_committed_motors_in_charge(self):
        f = lane()
        m = motor()
        m.act(f, "small_pads", target=f.ball, precise=True, possession=True)
        base = Controls(.1, -.1)
        self.assertTrue(m._correct(f, base).boost)
        for flag, value in (("danger", True), ("yielding", True), ("kickoff", 1),
                            ("possession", False), ("leap", (f.time, False)), ("sequence", object())):
            with self.subTest(flag=flag):
                prior = getattr(m, flag)
                setattr(m, flag, value)
                self.assertEqual(m._correct(f, base), base)
                setattr(m, flag, prior)
        # A yielding support car actually needs to release thrust and brake.
        m.support = m.yielding = True
        near = replace(f, ball=(-1700., 0., 93.))
        action = m._correct(near, Controls(1., boost=True))
        self.assertFalse(action.boost)
        self.assertLess(action.throttle, 0.)


if __name__ == "__main__":
    unittest.main()
