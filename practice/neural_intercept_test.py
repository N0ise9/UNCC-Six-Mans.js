"""Independent intercept physics, race order and forecast sharing."""
from dataclasses import replace
from math import hypot, pi
from unittest import TestCase

from arena import Car, Frame
from neural_intercept import HORIZON, _flight, _race, intercepts


class InterceptTests(TestCase):
    def setUp(self):
        self.car = Car(3, 0, (0, -1200, 17), (0, 900, 0), pi / 2, 33.)
        self.frame = Frame(0, self.car, (), (0, 0, 93), (0, 0, 0))

    def test_closer_defender_turns_away_and_does_not_reach_previous_position(self):
        for d in (1, -1):
            # The ball crosses the defender's starting position in .26s.
            # Their outward momentum prevents a challenge there.
            defender = Car(7, 1, (0, -300 * d, 17), (0, -2100 * d, 0), -d * pi / 2, 90)
            attacker = replace(self.car, pos=(0, -750 * d, 17), vel=(0, d * 1300, 0), yaw=d * pi / 2)
            race = intercepts(replace(self.frame, me=attacker, others=(defender,), velocity=(0, -1150 * d, 0)))
            self.assertLess(race[3].time, .35)
            self.assertGreater(race[7].time, .55)
            self.assertIs(race[3].car, attacker)

    def test_heading_boost_and_inertia_affect_ground_reach(self):
        still = replace(self.car, vel=(0, 0, 0), boost=0)
        def eta(car):
            return intercepts(replace(self.frame, me=car))[3].time
        self.assertLess(eta(replace(still, boost=44)), eta(still))
        self.assertLess(eta(still), eta(replace(still, yaw=-pi / 2)))
        self.assertLess(eta(replace(still, vel=(0, 1760, 0), yaw=-pi / 2)), eta(still))
        fast = replace(self.car, vel=(0, 2300, 0), boost=100)
        self.assertGreaterEqual(eta(fast), (1200 - 145) / 2300)
        self.assertEqual(eta(replace(self.car, pos=(0, -100, 17))), 0.)

    def test_cache_reuses_observation_across_seats_without_sharing_a_mutable_dict(self):
        rival = replace(self.car, id=6, team=1, pos=(200, 1350, 17), yaw=-pi / 2)
        out = replace(rival, id=8, demolished=True)
        first = replace(self.frame, others=(rival, out))
        second = replace(first, me=rival, others=(out, self.car))
        _race.cache_clear()
        result = intercepts(first)
        self.assertEqual(set(result), {3, 6})
        result.clear()
        self.assertEqual(set(intercepts(second)), {3, 6})
        self.assertEqual(_race.cache_info().hits, 1)
        intercepts(replace(first, others=(replace(rival, boost=0), out)))
        self.assertEqual(_race.cache_info().misses, 2)
        self.assertEqual(intercepts(replace(first, me=out, others=())), {})

    def test_game_prediction_preferred_and_short_slices_extended(self):
        frame = replace(self.frame, velocity=(0, 1500, 0),
                        prediction=((.1, (0, -100, 93)), (.9, (0, -900, 93))))
        hit = intercepts(frame)[3]
        self.assertLess(hit.time, .9)
        self.assertAlmostEqual(hit.point[1], -1000 * hit.time)
        self.assertAlmostEqual(hit.velocity[1], -1000)
        short = intercepts(replace(frame, prediction=frame.prediction[:1]))[3]
        self.assertGreater(short.time, .1)
        self.assertLess(short.point[1], -100)
        self.assertLess(short.velocity[1], 0)

    def test_approaching_aerial_car_beats_ground_jump_and_falling_car_lands(self):
        flying = replace(self.car, pos=(0, -650, 930), vel=(0, 1550, 0), grounded=False, boost=0)
        below = replace(self.car, id=5, pos=(0, -150, 17), vel=(0, 0, 0), boost=0)
        race = intercepts(replace(self.frame, me=flying, ball=(0, 0, 930), others=(below,)))
        self.assertLess(race[3].time, .45)
        self.assertGreater(race[5].time, .8)
        falling = replace(flying, pos=(0, -1200, 350), vel=(0, 0, -500))
        landing = intercepts(replace(self.frame, me=falling))[3]
        self.assertGreater(landing.time, intercepts(self.frame)[3].time)
        self.assertLess(landing.time, HORIZON)

    def test_high_trajectory_requires_fuel_even_if_immediately_overhead(self):
        high = (0, 0, 1220)
        grounded = replace(self.car, vel=(0, 0, 0), pos=(0, -200, 17), boost=5)
        powered = replace(grounded, id=4, boost=100)
        race = intercepts(replace(self.frame, me=grounded, others=(powered,), ball=high,
                                  prediction=((HORIZON, high),)))
        self.assertEqual(race[3].time, HORIZON)
        self.assertTrue(1.0 < race[4].time < HORIZON)
        self.assertEqual(race[4].point, high)

    def test_floor_walls_backboard_and_ceiling_bounce_without_crossing_the_arena(self):
        for pos, vel, axis, sign in [
            ((3890, 0, 93), (1300, 0, 0), 0, -1),
            ((0, -4960, 750), (0, -1500, 0), 1, 1),
            ((0, 0, 200), (0, 0, -1400), 2, 1),
            ((0, 0, 1870), (0, 0, 1400), 2, -1),
        ]:
            with self.subTest(pos=pos):
                path = list(_flight(pos, vel, ()))
                self.assertTrue(any(v[axis] * sign > 0 for t, _, v in path if t < .25))
                for t, (x, y, z), velocity in path:
                    self.assertLessEqual(abs(x), 4003)
                    self.assertLessEqual(abs(y), 5027)
                    self.assertTrue(93 <= z <= 1955)
                    self.assertLessEqual(hypot(*velocity), 6000)

    def test_open_goal_ends_prediction_before_late_interception(self):
        frame = replace(self.frame, ball=(0, 4880, 110), velocity=(0, 1550, 0))
        missed = intercepts(frame)[3]
        self.assertEqual(missed.time, HORIZON)
        self.assertGreater(missed.point[1], 5120)
        self.assertGreater(missed.velocity[1], 0)
