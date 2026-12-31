"""Conditional action credit, 30 Hz timing and cross-engine inference."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from arena import Car, Controls, Frame
from gpu_actor import Actor
from league_precision import device_midpoint, midpoint
from match_exchange import values
from match_freedom import DirectLearner, INPUTS
from match_live import Driver
from tests.gpu.neural_gpu_observations_test import car_state


class Precision(unittest.TestCase):
    def test_device_and_live_both_colors(self):
        team = [Car(i, i, (32, -456, 82), (-409, 300, 666), .75, 54, False, .1, .5)
                for i in range(2)]
        ball = (98., 123., 98., -615., 37., 200.)
        f = SimpleNamespace(cars=torch.tensor([[car_state(car) for car in team]]),
                            touched=torch.tensor([[True, False]]), ball=torch.tensor([ball]))
        x = torch.rand(1, 2, INPUTS)
        x[..., -8:] = 0.
        command = Controls(-.5, .75, -.2, .45, .9, False, True)
        controls = torch.tensor([[values(command)]*2])
        y = device_midpoint(x, f, controls, torch.tensor([[1., -1.]]))
        for i, car in enumerate(team):
            frame = Frame(1., car, (team[1-i],), ball[:3], ball[3:], touched=i == 0,
                          flip_available=True)
            z = midpoint(x[0, i].numpy(), frame, command)
            np.testing.assert_allclose(y[0, i].numpy(), z, atol=1e-6)
        torch.testing.assert_close(x[..., 21:193], y[..., 21:193])
        self.assertFalse(y[..., -8:].any())

    def test_lan_one_correction_per_window_and_legacy_holds(self):
        import match_freedom
        me = Car(0, 0, (0, -700, 17), (0, 200, 0), 1.57, 40)
        frame = Frame(0., me, (replace(me, id=1, team=1),), (0, 44, 98), (40, 90, 55))
        actor = DirectLearner("cpu").export()
        for fast in (True, False):
            driver = Driver(SimpleNamespace(actor=replace(actor, precision=fast),
                                            weights=None, control_mode="champion"))
            with patch("match_freedom.sample", wraps=match_freedom.sample) as sampling:
                for tick in (0, 1, 3, 4, 4, 6, 7, 8, 13, 15):
                    driver.step(replace(frame, time=tick/120.))
                phases = [call.args[1][193] for call in sampling.call_args_list]
                self.assertEqual(phases, [0., 1., 0., 1.] if fast else [0., 0.])

    def test_conditional_log_prob_and_gradient(self):
        actor = Actor(0, "cpu", None)
        # Fresh models start with a zero output matrix, so the first step
        # would have no gradient into either hidden layer.
        with torch.no_grad():
            actor.model[-1].weight[0].fill_(.01)
        x = torch.zeros(8, 2, INPUTS)
        y = x.clone()
        y[..., 193] = 1.
        first, second = actor.sample(x), actor.sample(y)
        enabled = torch.ones_like(first.value, dtype=torch.bool)
        rewards = second.action[..., 0].clone()
        args = (x, first.action, first.log_prob, first.value, rewards, ~enabled, x[0])
        stale = (y, second.action, second.log_prob+.2, enabled)
        with self.assertRaisesRegex(ValueError, "Stale"):
            actor.update(*args, midpoint=stale, epochs=1)
        mid = (y, second.action, second.log_prob, enabled)
        raw = enabled.clone()
        raw[0, 0] = False
        with self.assertRaisesRegex(ValueError, "Stale"):
            actor.update(*args, policy_mask=raw,
                         midpoint=mid, epochs=1)
        before = actor.model[0].weight[:, 193].detach().clone()
        result = actor.update(*args, midpoint=mid, epochs=1)
        self.assertEqual(result["fineDecisions"], 16)
        self.assertEqual(result["epochs"], 1)
        self.assertFalse(torch.equal(before, actor.model[0].weight[:, 193]))
