"""Forecast accuracy, causal features, learning boundaries and migration."""
from copy import deepcopy
from unittest import TestCase

import numpy as np
import torch

from ball_flight import flight
from league_ball_blend import Blender, CATEGORIES
from league_ball_flight import TIMES, inputs
from league_ball_flight import car_displacement, projected, SCALE
from league_world import World
from league_large_lessons import LargeStudent
from match_policy import BASE_WIDTH
from tests.league.neural_league_world_test import examples


class BallForecasts(TestCase):
    def test_bounds_cover_height_and_side_walls_and_preserve_goal_opening(self):
        x = examples(4).x.zero_()
        motion = torch.zeros(4, 3, 13)
        motion[..., :3] = torch.tensor([[-3., 3., -1.], [3., -3., 1.], [0., 2.4, .1]])
        motion[..., 7:10] = torch.tensor([[-1., -1., -.2], [1., 1., 1.], [0., 1., .06]])
        path = projected(x, motion, torch.tensor(SCALE), torch)
        torch.testing.assert_close(path[0, :, :3]*2300.,
                                   torch.tensor([[-4096.,5120.,0.], [4096.,-5120.,2048.], [0.,5520.,230.]]))
        torch.testing.assert_close(path[0, :, 7:10]*6000.,
                                   torch.tensor([[-4003.,-5027.,93.], [4003.,5027.,1955.], [0.,5213.,360.]]))
        other = torch.tensor([[[0., 0., 400.]]])
        delta = torch.tensor([[[[0., 0., -850.], [0., 0., 2000.]]]])
        fixed = car_displacement(other, delta, torch)
        torch.testing.assert_close(fixed[0, 0, :, 2], torch.tensor([-400.,1648.]))
        self.assertTrue((motion[..., 2] < 0.).any())  # Raw training output untouched.

    def test_flight_parity_and_gate_ignores_continuation_through_goal(self):
        ball = np.array([[100., 500., 93., 1150., -2100., 0., 1., 2., 0.],
                         [2800., 4300., 1600., 1300., 2000., 1780., 2., 5., 1.],
                         [0., 4500., 93., 0., 2400., 0., 1., 2., 0.]], np.float32)
        projected = flight(ball, TIMES, np)
        expected = flight(torch.from_numpy(ball), torch.from_numpy(TIMES), torch)
        for value, target in zip(projected, expected, strict=True):
            np.testing.assert_allclose(value, target, atol=.004)
        self.assertLess(projected[0][1, -1, 3], 0.)
        self.assertFalse(projected[1][2, -1])
        x = examples(4).x.zero_()
        x[:, 1] = 4500./5200.
        x[:, 2] = 93./2050.
        x[:, 19] = 2400./6000.
        motion, event = torch.zeros(4, 3, 13), torch.zeros(4, 3, 8)
        trace = {}
        out = Blender("cpu").combine(x, motion, motion, event, None, trace=trace)
        self.assertFalse(out.any())
        self.assertFalse(trace["blend"][..., 2].any())
        torch.testing.assert_close(trace["blend"].sum(-1), torch.ones(4, 3))

    def test_likelihood_and_other_car_approach_are_causal_and_side_specific(self):
        x = examples(4).x.zero_()
        x[:, 2] = 93./2050.
        events = torch.zeros(4, 3, 8)
        events[0, :, 0], events[1, :, 1] = 10., 10.
        mask = x[:, BASE_WIDTH+38:BASE_WIDTH+133].view(4, 5, 19)
        mask[..., 0] = 800./5200.
        mask[0, 0, 18] = mask[1, 2, 18] = mask[2, 2, 18] = 1.
        mask[2, 2, 17] = 1.
        delta = torch.zeros(4, 5, 3, 3)
        delta[..., 0] = -1600.  # Cross the ball, finish far away.
        mask[..., 2] = 93./5200.
        motion = torch.zeros(4, 3, 13)
        data, prior, _ = inputs(x, motion, motion, events[..., :4].softmax(-1), events,
                                (delta, torch.zeros(4, 5, 3)), Blender("cpu").constants, torch)
        self.assertTrue((data[0, :, 16] > .99).all())
        self.assertTrue((data[1, :, 20] > .99).all())
        self.assertFalse(data[0, :, 20:].any() or data[1, :, 16:20].any() or data[2:, :, 16:].any())
        self.assertTrue((prior[0, :, 2] > prior[1, :, 2]).all())
        self.assertTrue((prior[1, :, 0] > prior[0, :, 0]).all())

    def test_fit_reduces_error_without_gradients_into_reference_or_unknown_labels(self):
        blend = Blender("cpu")
        x = examples(8).x.zero_()
        motion = torch.zeros(8, 3, 13)
        base = torch.zeros_like(motion)
        event = torch.zeros(8, 3, 8)
        event[..., 1] = 10.
        motion[..., 7] = .2
        base.requires_grad_()
        target = motion.clone()
        target[:, 2] = torch.nan
        def estimate():
            return blend.combine(x, motion, base, event, None, train=True)
        first = estimate()
        for _ in range(45):
            blend.learn(estimate(), target, grouped=True)
        self.assertTrue((estimate()[:, :2, 7] > first[:, :2, 7]).all())
        self.assertIsNone(base.grad)
        saved = deepcopy(blend.state())
        restored = Blender("cpu", saved)
        actual = restored.combine(x, motion, base, event, None, train=True)
        restored.learn(actual, target, grouped=True)
        blend.learn(estimate(), target, grouped=True)
        for old, new in zip(blend.model.parameters(), restored.model.parameters(), strict=True):
            self.assertTrue(torch.equal(old, new))

    def test_validation_and_restoration_separate_situations_and_never_fit_held_out(self):
        w, student, batch = World("cpu"), LargeStudent("cpu"), examples(8)
        impact = torch.zeros(8, 3, 5)
        impact[:, :, 0] = torch.tensor([0, 0, 1, 2, 3, -1, 0, 0])[:, None]
        rebound = torch.zeros(8, 3, dtype=torch.bool)
        rebound[1] = True
        batch.motion[-2:, 2] = torch.nan
        before = deepcopy(w.blender.model.state_dict())
        w.validate(student, batch, impact=impact, rebound=rebound)
        row = w.report()["ballForecast"]
        self.assertEqual((row["updates"], row["batches"]), (0, 1))
        self.assertEqual([row["horizons"][2][k]["samples"] for k in CATEGORIES], [1]*6)
        self.assertEqual(row["horizons"][0]["flight"]["samples"], 3)
        self.assertFalse(w.blender.optimizer.state)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in w.blender.model.state_dict().items()))
        state = deepcopy(w.state())
        self.assertEqual(row, World("cpu", state).report()["ballForecast"])
        del state["boundedPaths"]
        migrated = World("cpu", state)
        self.assertEqual(len(migrated.before_bounds["situations"]), 1)
        self.assertEqual(migrated.report()["ballForecast"]["batches"], 0)
        self.assertEqual(World("cpu", migrated.state()).before_bounds, migrated.before_bounds)
        del state["blender"]
        old = World("cpu", state)
        self.assertIsNone(old.report()["replay"])
        self.assertEqual(old.state()["beforeBlend"]["replay"], state["replay"])
        old.learn(student, batch, impact=impact, rebound=rebound)
        self.assertEqual(old.blender.updates, 1)
        self.assertEqual(old.report()["ballForecast"]["batches"], 0)

    def test_forecasts_are_consistent_across_held_out_driver_and_planning_paths(self):
        w, student, batch = World("cpu"), LargeStudent("cpu"), examples(8)
        w.learn(student, batch)
        hidden = w.embedding(student, batch)
        held, _ = w.predict(hidden, batch)
        planned = w.forecast(batch.x, hidden, batch.actions)
        for a, b in zip(held, planned, strict=True):
            torch.testing.assert_close(a, b)
        w.blender.optimizer.zero_grad(set_to_none=True)
        w.optimizer.zero_grad(set_to_none=True)
        w.counts["updates"] = 512
        w.supervision(student).backward()
        self.assertFalse(any(p.grad is not None for p in w.blender.model.parameters()))
        self.assertFalse(any(p.grad is not None for p in w.models.parameters()))
        self.assertTrue(student.model.input.weight.grad.norm() > 0)
