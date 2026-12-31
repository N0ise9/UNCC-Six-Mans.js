"""World-model replay endpoints, contact deadlines and rebound evidence."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_world_data import HORIZONS, replay
from tests.league.neural_league_world_cars_test import timeline


class ReplayDeadlines(TestCase):
    def test_motion_between_native_packets_uses_one_deadline_for_every_seat(self):
        frames, cars, batch = timeline(1)
        # 400 ms falls nearer the frame after the deadline than the frame
        # before it. The other horizons also fall between native observations.
        time = frames[:, 0] = np.arange(len(frames), dtype=np.float32)*.037
        frames[:, 7] = 1500.*time
        frames[:, 10] = 1500.
        cars[:, :, 0] = cars[0, :, 0]+time[:, None]*cars[0, :, 3]
        capture = {}
        data = replay(batch, frames, 0, capture=capture)
        dt = torch.tensor(HORIZONS)
        torch.testing.assert_close(data.motion[0, :, 7]*6000., 1500.*dt)
        torch.testing.assert_close(data.motion[1, :, 7]*6000., -1500.*dt)
        torch.testing.assert_close(data.motion[0, :, 0]*2300., 50.*dt)
        torch.testing.assert_close(capture["cars"][0, 2, :, 0], 120.*dt, atol=.001, rtol=0.)
        self.assertFalse(capture["rebound"].any())
        self.assertEqual(capture["impact"][0, :, 0].tolist(), [0.]*3)

    def test_impulse_across_cutoff_is_neither_a_no_touch_nor_post_hit_motion(self):
        frames, cars, batch = timeline(1)
        frames[:, 0] = np.arange(len(frames))*.037
        frames[11:, 10] = 1400.  # first post-contact sample at 407 ms
        cars[11, 0, :3] = (0., 100., 210.)
        capture = {}
        data = replay(batch, frames, 0, capture=capture)
        self.assertTrue(data.motion[0, 0].isnan().all())
        self.assertTrue(capture["cars"][0, :, 0].isnan().all())
        self.assertEqual(data.touch[0].tolist(), [-1, 1, 1])
        self.assertEqual(capture["impact"][0, :, 0].tolist(), [-1., 1., 1.])
        self.assertAlmostEqual(float(capture["impact"][0, 1, 1]), .407, places=5)
        # A native frame exactly at the cutoff belongs to every horizon.
        frames[11, 0] = .4
        exact = replay(batch, frames, 0, capture=capture)
        self.assertEqual(exact.touch[0].tolist(), [1, 1, 1])
        self.assertEqual(capture["impact"][0, 0, 1], 1.)
        self.assertAlmostEqual(float(exact.motion[0, 0, 10]), 1400/6000)

    def test_unknown_prefix_timing_keeps_full_contact_supervision(self):
        frames, cars, batch = timeline(2)
        frames[:, 0] = np.arange(len(frames))*.037
        frames[6:, 10] = 1100.
        cars[6, 1, :3] = (0., 100., 210.)
        capture = {}
        data = replay(batch, frames, 0, capture=capture)
        self.assertEqual(data.touch[0].tolist(), [-1, -1, -1])
        self.assertEqual(capture["impact"][0, :, 0].tolist(), [2.]*3)
        self.assertTrue(data.motion[0].isfinite().all())

    def test_rebounds_require_surface_reversal_and_no_vehicle_contact(self):
        for axis, position, incoming in ((2, 110., -750.), (2, 1940., 750.),
                                         (0, -3990., -750.), (1, 5015., 750.)):
            with self.subTest(axis=axis, position=position):
                frames, cars, batch = timeline(1)
                frames[:, 7] = 1250.
                frames[:, 7+axis] = position
                frames[:15, 10+axis] = incoming
                frames[15:, 10+axis] = -.6*incoming
                capture = {}
                replay(batch, frames, 0, capture=capture)
                self.assertEqual(capture["rebound"][0].tolist(), [False, True, True])
                self.assertFalse(capture["rebound"][30].any())  # after the rebound
                # Proximity to either native pose defeats a clean surface label.
                cars[14, 1, :3] = frames[14, 7:10]
                replay(batch, frames, 0, capture=capture)
                self.assertFalse(capture["rebound"][0].any())
                self.assertEqual(capture["impact"][0, :, 0].tolist(), [0., -1., -1.])

    def test_bounce_then_car_contact_and_unexplained_impulses_are_distinct(self):
        frames, cars, batch = timeline(1)
        frames[:, 9] = 100.
        frames[:5, 12] = -700.
        frames[5:, 12] = 420.
        frames[17:, 10] = 1250.
        cars[17, 1, :3] = (0., 70., 20.)
        capture = {}
        replay(batch, frames, 0, capture=capture)
        self.assertEqual(capture["rebound"][0].tolist(), [True, False, False])
        self.assertEqual(capture["impact"][0, :, 0].tolist(), [0., 3., 3.])
        # A midair reversal with no nearby car is uncertain, not a wall.
        frames[:, 9] = 740.
        replay(batch, frames, 0, capture=capture)
        self.assertFalse(capture["rebound"][0].any())
        self.assertEqual(capture["impact"][0, :, 0].tolist(), [-1.]*3)
        for size in (0, 2):
            short = SimpleNamespace(**{k: v[:size] for k, v in vars(batch).items()})
            replay(short, frames, 0, capture=capture)
            self.assertEqual(capture["rebound"].shape, (0, 3))
            self.assertEqual(capture["rebound"].dtype, torch.bool)

    @skipUnless(torch.cuda.is_available(), "GPU required")
    def test_deadlines_and_rebounds_match_on_cpu_and_gpu(self):
        frames, _, batch = timeline(3)
        frames[:, 0] = np.arange(len(frames))*.037
        frames[:, 9] = 97.
        frames[:11, 12] = -840.
        frames[11:, 12] = 440.
        gpu = SimpleNamespace(**{k: v.cuda() for k, v in vars(batch).items()})
        cpu_capture, gpu_capture = {}, {}
        cpu = replay(batch, frames, 0, capture=cpu_capture)
        cuda = replay(gpu, frames, 0, capture=gpu_capture)
        torch.testing.assert_close(tuple(cpu), tuple(a.cpu() for a in cuda), equal_nan=True)
        for key in cpu_capture:
            torch.testing.assert_close(cpu_capture[key], gpu_capture[key].cpu(), equal_nan=True)
