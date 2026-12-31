"""Regression checks for the large driver's future behavior supervision."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

import league_large_targets as future


def sample(mode=2, n=65, hz=20, device="cpu"):
    f = torch.zeros(n, 16+42*mode, device=device)
    f[:, 0] = torch.arange(n, device=device)/hz
    f[:, 1] = mode
    f[:, 3] = 300.-f[:, 0]
    f[:, 9] = 93.
    cars = f[:, 16:].view(n, 2*mode, 21)
    cars[..., 0] = (torch.arange(2*mode, device=device)+1)*350.
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    a = f.new_zeros(n, 2*mode, 8)
    return f, a, cars


class LargeTargets(TestCase):
    def test_native_packet_timing_and_disjoint_taps(self):
        for hz in (20, 40):
            f, a, _ = sample(hz=hz)
            a[:, 0, 1] = f[:, 0]
            a[1, 0, 5] = 1.
            a[hz//4, 0, 6] = 1.
            a[hz//4+1, 0, 7] = 1.
            a[hz, 0, 5] = 1.
            y = future.targets(f, a)
            self.assertEqual(y.shape, (len(f), 4, 128))
            steps = y[0, 0, :32].view(4, 8)
            torch.testing.assert_close(steps[:, 1], torch.tensor(future.HORIZONS))
            self.assertEqual(steps[:, 5:].tolist(), [[1,0,0],[0,1,0],[0,0,1],[1,0,0]])
            self.assertFalse(y[-1].isfinite().any())
            self.assertTrue(y[-4, :, 8:].isnan().all())

    def test_never_rejoin_across_missing_packets_or_brief_state_changes(self):
        for channel in (0, 2, 4, 5, 6):
            f, a, _ = sample()
            f[3, channel] += 1.
            y = future.targets(f, a)
            self.assertTrue(y[0, :, :8].isfinite().all())
            self.assertTrue(y[0, :, 8:].isnan().all())
            self.assertTrue(y[4, :, :32].isfinite().all())
        f, a, _ = sample()
        f[3:, 0] -= 3.
        self.assertTrue(future.targets(f, a)[0, :, 8:].isnan().all())

    def test_unknown_buttons_are_not_releases_and_unknown_axes_have_no_gradient(self):
        f, a, _ = sample()
        a[1, 0, 5:7] = torch.nan
        a[2, 0, 6] = 1.
        a[2, 0, 2:5] = torch.nan
        y = future.targets(f, a).flatten(0, 1)
        self.assertTrue(y[0, 2:6].isnan().all())
        self.assertEqual(y[0, 6], 1.)
        pred = torch.ones_like(y, requires_grad=True)
        loss = future.objective(pred, y)
        self.assertEqual(loss.shape, (len(y),))
        self.assertTrue(loss.isfinite().all())
        self.assertEqual(loss[-1], 0.)
        loss.sum().backward()
        self.assertTrue(pred.grad.isfinite().all())
        self.assertFalse(pred.grad[y.isnan()].any())
        self.assertTrue(pred.grad[y.isfinite()].any())

    def test_other_car_role_tracks_observed_player_through_order_reversal(self):
        for mode in (1, 2, 3):
            f, a, cars = sample(mode)
            cars[10:, mode, 0] = 3000.
            cars[10:, mode, 3] = 1150.
            cars[10:, 0, 3] = 230.
            a[2, mode, 5] = 1.
            a[17, mode, 6] = 1.
            world = future.targets(f, a)[0, :, 32:].reshape(2*mode, 2, 6, 8)
            self.assertTrue(world[:, :, mode-1:2].isnan().all())
            self.assertTrue(world[:, :, mode+2:5].isnan().all())
            self.assertEqual(world[0, :, 2, 0].tolist(), [.5, .5])
            self.assertEqual(world[0, :, 2, 6:].tolist(), [[1, 0], [0, 1]])
            self.assertAlmostEqual(float(world[mode, 0, 2, 0]), -.1)
            self.assertEqual(world[mode, 0, 2, 3], -1.)
            if mode > 1:
                cars[0, mode+1, 0] = cars[0, mode, 0]
                tied = future.targets(f, a)[0, 0, 32:].reshape(2, 6, 8)
                self.assertTrue(tied[:, 2:4].isnan().all())

    def test_observed_ball_departure_and_goal_lanes_are_team_relative(self):
        f, a, _ = sample(1)
        f[:, 8] = 3300.+f[:, 0]*500.
        f[1:11, 11] = 500.
        f[11:, 7] = 1200.
        ball = future.targets(f, a)[0, :, 32:].view(2, 2, 6, 8)[:, :, 5]
        self.assertEqual(ball[0, :, 6:].tolist(), [[1, 0], [0, 0]])
        self.assertEqual(ball[1, :, 6:].tolist(), [[0, 1], [0, 0]])
        self.assertAlmostEqual(float(ball[0, 0, 1]), 500./6000)
        self.assertAlmostEqual(float(ball[1, 0, 4]), -250./3000)

    def test_same_team_roster_permutations_do_not_change_any_target(self):
        f, a, cars = sample(3)
        cars[5:, :, 3] = torch.arange(6)*250.
        a[12:16, :, 5] = torch.arange(6)%2
        expected = future.targets(f, a)
        swap = [2, 0, 1, 4, 3, 5]
        cars.copy_(cars[:, swap])
        actual = future.targets(f, a[:, swap])
        torch.testing.assert_close(actual, expected[:, swap], equal_nan=True)

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_capture_matches_native_across_rosters_lengths_and_temporal_cuts(self):
        with patch.object(future, "_GRAPHS", {}):
            for mode in (1, 2, 3):
                prior = None
                for n in (715, 276):
                    f, a, _ = sample(mode, n, 30, device="cuda")
                    a[2::6, :, 5] = 1.
                    a[1::5, :, 4] = torch.nan
                    f[127, 6] = 1.
                    expected = future._build(f, a)
                    actual = future.targets(f, a)
                    self.assertIsNotNone(future._GRAPHS[f.device, f.shape[1]])
                    torch.testing.assert_close(expected, actual, equal_nan=True)
                    if prior is not None:
                        torch.testing.assert_close(*prior, equal_nan=True)
                    prior = expected, actual
            self.assertEqual(len(future._GRAPHS), 3)
