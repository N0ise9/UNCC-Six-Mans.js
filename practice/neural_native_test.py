"""Differential checks for the optional field observation accelerator."""
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from arena import Car, Frame
from neural_features import observe
from neural_intercept import _car, _flight, _race, intercepts
import neural_native
from neural_play import rotation
from neural_pressure import _read, read_play


def fields(n, size=None):
    rng = Random(7429)
    u = rng.uniform
    for i in range(n):
        cars = []
        for j in range(2 * (size or (i % 3 + 1))):
            grounded = rng.random() < .65
            point = u(-4000, 4000), u(-5100, 5100), 17. if grounded else u(17, 1955)
            velocity = u(-2100, 2100), u(-2100, 2100), 0. if grounded else u(-1700, 1600)
            cars.append(Car(j, j % 2, point, velocity, u(-pi, pi), rng.choice((0., 100., u(0, 100))),
                            grounded, u(-1.4, 1.4), u(-pi, pi)))
        ball = u(-4003, 4003), u(-5120, 5120), rng.choice((93., u(93, 1955)))
        velocity = u(-3600, 3600), u(-3600, 3600), u(-2000, 2000)
        yield tuple(cars), ball, velocity


class NativeTests(TestCase):
    def setUp(self):
        _race.cache_clear()
        self.addCleanup(_race.cache_clear)

    def test_missing_library_and_live_forecast_use_reference(self):
        cars, ball, velocity = next(fields(1))
        with patch("neural_native._kernel", None):
            hits = _race(cars, ball, velocity, ())
        expected = tuple(_car(car, tuple(_flight(ball, velocity, ()))) for car in cars)
        self.assertEqual(hits, expected)
        self.assertTrue(all(h.cues is None for h in hits))
        with patch("neural_intercept.native_hits", side_effect=AssertionError("ignored supplied forecast")):
            forecast = ((.051, (0., 15., 100.)), (.215, (0., 101., 97.)))
            path = tuple(_flight(ball, velocity, forecast))
            self.assertEqual(_race(cars, ball, velocity, forecast), tuple(_car(c, path) for c in cars))

    @skipUnless(neural_native.available(), "Build the Rust accelerator with neural_native.py")
    def test_trajectories_and_awareness_match_python(self):
        cars, _, _ = next(fields(1, 3))
        near = replace(cars[0], pos=(0, 0, 17), vel=(0, 0, 0), grounded=True)
        special = [
            ((near,), (0, 0, 93), (0, 0, 0)),
            (cars, (4003, -3900, 1955), (3500, -2600, 1120)),
            (cars, (0, -5010, 99), (0, -3500, -2000)),
            (cars, (450, 4850, 650), (0, 2400, 0)),
            (cars, (0, 1000, 210), (348.65895844121945, -1222.4480283037828, -2035.6958880920497)),
            (cars, (1200, 4850, 220), (0, 2400.001, 0)),
            (cars, (-3900, -3950, 100), (-2200, -2200, -900)),
        ]
        for cars, ball, velocity in (*special, *fields(512)):
            path = tuple(_flight(ball, velocity, ()))
            reference = {car.id: _car(car, path) for car in cars}
            actual = _race(cars, ball, velocity, ())
            self.assertEqual(actual, tuple(reference.values()))
            for hit in actual:
                self.assertIsNotNone(hit.cues)
                for x, y in zip(hit.cues, _read(hit.car, ball, velocity, reference), strict=True):
                    self.assertAlmostEqual(x, y, places=12)

    @skipUnless(neural_native.available(), "Build the Rust accelerator with neural_native.py")
    def test_same_network_inputs_roles_and_shot_reads_across_seats(self):
        def results(frames):
            _race.cache_clear()
            return (np.stack([observe(frame) for frame in frames]), rotation(frames),
                    [read_play(frame, intercepts(frame)) for frame in frames])

        for cars, ball, velocity in fields(48):
            frames = [Frame(0., car, tuple(c for c in cars if c.id != car.id), ball, velocity)
                      for car in cars if car.team == 0]
            inputs, roles, reads = results(frames)
            with patch("neural_native._kernel", None):
                original, expected_roles, expected_reads = results(frames)
            np.testing.assert_array_equal(inputs, original)
            self.assertEqual(roles, expected_roles)
            self.assertEqual(reads, expected_reads)
