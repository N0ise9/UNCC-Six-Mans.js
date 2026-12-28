"""Check the learner's unopposed ball path against a separate running arena."""
from dataclasses import replace
from math import dist
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from arena import Car, Frame
from match_forecast import forecast
from simulation import _init_field, rs


def observed(pos, velocity, spin):
    car = Car(1, 0, (0., -2700., 17.), (0., 0., 0.), 0., 50.)
    return Frame(7., car, (), pos, velocity, spin=spin)


class BallForecast(TestCase):
    def compare(self, frame, score=(0, 0)):
        _init_field()
        empty = rs.Arena(rs.GameMode.SOCCAR)
        empty.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                          ang_vel=rs.Vec(*frame.spin)))
        enriched = forecast(frame)
        self.assertEqual(replace(enriched, prediction=()), frame)
        samples = enriched.prediction
        for i in range(1, 91):
            empty.step(4)
            actual = empty.ball.get_state().pos.as_tuple()
            self.assertGreaterEqual(len(samples), i)
            seconds, pos = samples[i-1]
            self.assertAlmostEqual(seconds, i/30.)
            self.assertLessEqual(dist(actual, pos), .01, f"Ball position at tick {4*i}")
            if empty.blue_score or empty.orange_score:
                break
        self.assertEqual((empty.blue_score, empty.orange_score), score)
        self.assertEqual(len(samples), i)
        return [point for _, point in samples]

    def test_new_trajectory_reaches_both_simulation_and_live_policy_inputs_after_a_hit(self):
        from match_context import BALL_SAMPLES
        from match_free_play import Adapter
        from match_freedom import Direct, SHAPES, sample
        from match_live import Driver
        from match_policy import BASE_WIDTH
        from neural_features import V4_WIDTH, V5_WIDTH
        from neural_field import TIMES
        from arena import Controls

        weights = Direct(tuple(np.zeros(s, np.float32) for s in SHAPES))
        live = Driver(SimpleNamespace(weights=(), actor=weights))
        practice = Adapter(weights, np.random.default_rng(9))
        offset = BASE_WIDTH + BALL_SAMPLES.start - (V5_WIDTH-V4_WIDTH)
        old = forecast(observed((1400., 2700., 660.), (110., 1730., 500.), (2., -1., 3.)))
        changed = replace(old, time=old.time+1/15., velocity=(2000., -1310., 250.), touched=True)
        for frame in (old, changed):
            with patch("match_freedom.sample", wraps=sample) as calls:
                live.step(frame)
                cmd, record = practice.step(frame, None, None)
            np.testing.assert_array_equal(calls.call_args_list[0].args[1], record.x)
            practice.executed(Controls())
            path = forecast(frame).prediction
            for j, t in enumerate(TIMES):
                i = offset + 7*j
                self.assertEqual(record.x[i], 1.)
                predicted = record.x[i+1:i+4]*[4096, 5200, 2050]
                np.testing.assert_allclose(predicted, path[round(t*30)-1][1], atol=.001)

    def test_airborne_sidewall_and_backboard_rebounds(self):
        side = self.compare(observed((3400., 2100., 850.), (1800., 300., 450.), (1., 2., 3.)))
        self.assertGreater(max(x for x, _, _ in side), 3960.)
        self.assertLess(side[-1][0], 2000.)
        back = self.compare(observed((1700., 2600., 620.), (-150., 1750., 900.), (1., -.6, -2.)))
        self.assertGreater(max(y for _, y, _ in back), 4990.)
        self.assertLess(back[-1][1], 3700.)

    def test_floor_bounce_changes_with_spin_at_same_position_and_velocity(self):
        frame = observed((-1000., -500., 280.), (850., 1300., -500.), (3., -2., 1.))
        spinning = self.compare(frame)
        still = self.compare(replace(frame, spin=(0., 0., 0.)))
        self.assertGreater(dist(spinning[-1], still[-1]), 1.)
        self.assertEqual([p for _, p in forecast(replace(frame, spin=None)).prediction], still)

    def test_fresh_measurements_override_an_old_path_after_a_hit(self):
        old = forecast(observed((0., 1500., 720.), (0., -1200., 240.), (0., 1., 0.)))
        hit = replace(old, velocity=(0., 2100., 850.), touched=True)
        new = forecast(hit)
        self.assertLess(old.prediction[0][1][1], old.ball[1])
        self.assertGreater(new.prediction[0][1][1], hit.ball[1])
        self.assertEqual(new, forecast(replace(hit, prediction=())))

    def test_stop_on_the_first_scored_sample_in_each_direction(self):
        for d in (-1, 1):
            with self.subTest(direction=d):
                frame = observed((0., d*3300., 180.), (30., d*1900., 125.), (1., .5, -3.))
                path = self.compare(frame, (1, 0) if d == 1 else (0, 1))
                self.assertLess(len(path), 90)
                reversed_path = self.compare(replace(frame, velocity=(30., -d*1900., 125.)))
                self.assertLess(d*reversed_path[0][1], d*frame.ball[1])
