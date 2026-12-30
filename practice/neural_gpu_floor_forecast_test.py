"""Check the tensor predictor against RocketSim without launching GPU physics."""
import unittest

import torch

from gpu_observations import _flight
from match_guard import _predictor


def reference(row):
    rs, predictor = _predictor()
    state = rs.BallState(pos=rs.Vec(*row[:3]), vel=rs.Vec(*row[3:6]), ang_vel=rs.Vec(*row[6:]))
    steps = predictor.get_ball_prediction(state, 1000, 91, 4)
    return torch.tensor([(*s.pos.as_tuple(), *s.vel.as_tuple()) for s in steps])


class FloorForecast(unittest.TestCase):
    def test_mirrored_defense_shots_cover_the_correct_time_window(self):
        # The uncorrected forecast reached the goal 7 to 14 samples too early.
        rows = [(x*side, y*side, 93.15, 0., speed*side, 0., 0., 0., 0.)
                for x, y, speed in ((0., -400., -2100.), (380., -950., -2000.), (-480., -1200., -2200.))
                for side in (1, -1)]
        paths, valid, goals = _flight(torch.tensor(rows), torch.arange(91)/30)
        for i, row in enumerate(rows):
            actual = reference(row)
            first = int((actual[:, 1].abs() >= 5213.).nonzero()[0, 0])
            self.assertEqual(int(goals[i].sum()), 1)
            self.assertLessEqual(abs(int(goals[i].int().argmax())-first), 1)
            self.assertEqual(bool(valid[i, 78]), first >= 78)  # 2.6 s forecast token
            torch.testing.assert_close(paths[i, :first, 1], actual[:first, 1], atol=10., rtol=0.)
            torch.testing.assert_close(paths[i, :first, 4], actual[:first, 4], atol=10., rtol=0.)

    def test_spin_can_slow_accelerate_or_turn_a_sliding_ball(self):
        rows = [(0., -1000., 93.15, 0., v, 0., wx, wy, 0.)
                for v, wx, wy in ((100., -5., 0.), (300., 5., 0.), (500., 0., 5.),
                                  (500., 0., -5.), (900., -5., 0.), (0., 0., 0.))]
        paths, valid, goals = _flight(torch.tensor(rows), torch.arange(91)/30)
        self.assertTrue(valid.all() and not goals.any())
        for i, row in enumerate(rows):
            axes = [0, 1, 3, 4]
            torch.testing.assert_close(paths[i, :, axes], reference(row)[:, axes], atol=11., rtol=0.)
        self.assertTrue(torch.isfinite(paths).all())

    def test_airborne_or_lifting_ball_keeps_air_drag(self):
        balls = torch.tensor([[0., 0., 93.15, 160., 2200., 500., 3., -1., .5],
                              [0., 0., 160., 400., -400., 0., 2., 1., .1]])
        times = torch.arange(91)/30
        for a, b in zip(_flight(balls, times), _flight(balls[:, :6], times), strict=True):
            torch.testing.assert_close(a, b, atol=0., rtol=0.)
