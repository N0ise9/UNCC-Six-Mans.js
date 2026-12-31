"""League field observations agree between live inference and GPU self-play."""
from dataclasses import replace
from math import pi
import unittest

import numpy as np
import torch

from arena import Car, Controls, Frame
from gpu_observations import observe
from league_senses import DeviceSenses, Senses
from match_context import Context
from match_free_play import _observation
from tests.gpu.neural_gpu_observations_test import car_state, opening


def _prepare(frame):
    return _observation(frame, Context(), None, None, None, None, Controls(), None)


class LeagueSensesTest(unittest.TestCase):
    def test_live_parity_all_seats_and_sizes(self):
        backend = "cuda" if torch.cuda.is_available() else "cpu"
        for size in (1, 2, 3):
            team = [Car(i, i//size, (35, d*(210 + 1690*(i % size)), 17), (0, -500*d, 0),
                        -d*pi/2, 25, pitch=.09*i, roll=-.12*i, angular=(.1, -.5, .45))
                    for i in range(2*size) for d in (-1 if i < size else 1,)]
            cars = torch.tensor([[car_state(car) for car in team]], device=backend)
            device = DeviceSenses(cars)
            drivers = [Senses() for _ in team]
            for j in range(3):
                ball = (30., -40., 100., 80.*j, 75.*j, 120.*j, -.4*j, .8*j, .1*j)
                state = cars.new_tensor([ball])
                x = observe(cars, state, cars.new_zeros((1, 34)), cars.new_zeros((1, len(team), 8)))
                x[..., 193:197] = .75
                original = x.clone()
                device.write(x, cars, state)
                torch.testing.assert_close(original[..., :113], x[..., :113])
                torch.testing.assert_close(original[..., 193:], x[..., 193:])
                for i, me in enumerate(team):
                    frame = Frame(j/15, me, tuple(c for c in team if c != me),
                                  ball[:3], ball[3:6], spin=ball[6:])
                    row = _prepare(frame)
                    before = row.copy()
                    drivers[i].write(row, frame)
                    np.testing.assert_array_equal(row[:113], before[:113])
                    np.testing.assert_array_equal(row[193:], before[193:])
                    np.testing.assert_allclose(row[113:193], x[0, i, 113:193].cpu().numpy(),
                                               atol=2e-6, err_msg=str((size, j, i)))
                    self.assertTrue((np.abs(row[113:193]) <= 1.).all())

    def test_crossing_traffic_body_axes_and_missing_spin(self):
        me = Car(0, 0, (0, 0, 17), (0, 0, 0), pi/2, 40)
        foe = Car(1, 1, (1000, 0, 17), (-1000, 0, 0), pi, 15)
        frame = Frame(1., me, (foe,), (0, 800, 17), (600, 0, 0))
        driver = Senses()
        row = _prepare(frame)
        driver.write(row, frame)
        np.testing.assert_allclose(row[119:125], (1., 0., 0., 0., -.1, 0.), atol=1e-6)
        # One rival, aimed at us. At this speed we'll meet in one second.
        np.testing.assert_allclose(row[151:155], (1000/4600, 1., 1/1.5, 1.), atol=1e-6)
        self.assertFalse(row[125:145].any() or row[155:175].any())
        for i in (1, 2):
            next_frame = replace(frame, time=1.+i/15, spin=(0., i, 0.),
                                 others=(replace(foe, demolished=True),))
            row = _prepare(next_frame)
            driver.write(row, next_frame)
            self.assertFalse(row[125:175].any())
            self.assertAlmostEqual(row[117], (i-1)/6)
        restart = replace(frame, time=2., kickoff=True, spin=(1., 1., 1.))
        row = _prepare(restart)
        driver.write(row, restart)
        self.assertFalse(row[113:119].any())

    def test_long_memory_reset_and_respawn(self):
        cars, ball, pads, previous = opening(1)
        device = DeviceSenses(cars)
        ball[:, 1] = 2600.
        row = observe(cars, ball, pads, previous)
        for _ in range(15*20):
            device.write(row, cars, ball)
        ball[:, 1] = -2600.
        row = observe(cars, ball, pads, previous)
        for _ in range(15*20):
            device.write(row, cars, ball)
        self.assertLess(row[0, 0, 176], -.49)
        self.assertGreater(row[0, 0, 185], -.2)
        self.assertAlmostEqual(row[0, 0, 185].item(), -row[0, 1, 185].item(), places=5)
        device.reset(torch.tensor([True, False]))
        cars[1, 0, 18] = 1.
        device.write(row, cars, ball)
        self.assertFalse(row[1, 0, 113:193].any())
        cars[1, 0, 18] = 0.
        ball[:, 3] = 900.
        row = observe(cars, ball, pads, previous)
        device.write(row, cars, ball)
        self.assertAlmostEqual(row[0, 0, 185].item(), -.5, places=5)
        self.assertAlmostEqual(row[1, 0, 185].item(), -.5, places=5)
        self.assertLess(row[1, 1, 185].item(), .2)
        self.assertEqual(row[1, 0, 113], 0.)
        self.assertAlmostEqual(row[1, 1, 113].item(), -.3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph requires a GPU")
    def test_graph_capture_tracks_inputs_and_field_reset(self):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            cars, ball, pads, previous = opening(3, device="cuda")
            device = DeviceSenses(cars)
            mask = torch.ones(2, dtype=torch.bool, device="cuda")
            x = observe(cars, ball, pads, previous)
            for _ in range(3):
                device.reset(mask)
                device.write(x, cars, ball)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                device.reset(mask)
                device.write(x, cars, ball)
            graph.replay()
            mask[1] = False
            ball[:, 6] = 3.
            graph.replay()
        stream.synchronize()
        self.assertEqual(x[0, 0, 116], 0.)
        self.assertEqual(x[1, 0, 116], .5)
        self.assertEqual(x[1, 3, 116], -.5)


if __name__ == "__main__":
    unittest.main()
