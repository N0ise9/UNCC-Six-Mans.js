"""The steering lesson trains weights without replacing any match command."""
from unittest import TestCase
from unittest.mock import patch

import torch

from gpu_actor import Actor
from league_steering import Steering, WARM_UPDATES, WARM_STEPS, anchor_cost, directions
from league_symmetry import reflect
from match_policy import BASE_WIDTH


class Teaching(TestCase):
    def setUp(self):
        torch.manual_seed(379)
        self.a = Actor(0, "cpu", None)
        self.a.anchor(self.a.model.state_dict())
        self.a.set_exploration(.21)

    def test_random_bearing_labels_have_both_sides_and_fine_control(self):
        x, y = directions("cpu")
        self.assertFalse(x[:, 13].any())
        self.assertTrue(x[:, 11].all())
        self.assertTrue(((x[:, 119] < 0.) & (y < 0.)).any())
        self.assertTrue(((x[:, 119] < 0.) & (y > 0.)).any())
        self.assertTrue((y.abs() < .3).any())
        self.assertTrue((y.abs() > .99).any())
        torch.testing.assert_close(y, (4.*torch.atan2(x[:, 120],x[:, 119])).clamp(-1., 1.),
                                   atol=5.e-5, rtol=1.e-5)
        self.assertFalse(torch.equal(x, directions("cpu")[0]))

    def test_anchor_change_applies_to_steer_only_on_available_first_car(self):
        x, _ = directions("cpu", 6)
        x[1, 13] = x[2, 26] = x[3, BASE_WIDTH+36] = x[4, 2] = 1.
        x[5, 11] = 0.
        out = torch.zeros(6, 14)
        original = self.a.driver._distribution(out)
        for axis in (0, 1, 2, 3, 4, 10, 11, 12):
            new = out.clone()
            new[:, axis] = .4
            other = self.a.driver._distribution(new)
            kl = sum(torch.distributions.kl_divergence(a,b).sum(-1) for a,b in zip(original, other))
            if axis == 1:
                kl[0] *= .05
            torch.testing.assert_close(anchor_cost(x, original, other), kl)

    def test_mirrored_corrections_continue_after_initial_intensive_period(self):
        data = directions("cpu", 8)
        steering = Steering(self.a, WARM_UPDATES, data)
        self.assertEqual(steering.steps, 0)
        torch.testing.assert_close(steering.routes[0][8:], reflect(data[0]))
        torch.testing.assert_close(steering.routes[1][8:], -data[1])
        steering.practice(self.a.model).backward()
        final = self.a.model[4].weight.grad
        self.assertGreater(float(final[1].norm()), 0.)
        self.assertFalse(final[2:].any())

    def test_intensive_steps_share_the_policy_rollback_and_keep_learner_counters(self):
        a = self.a
        x = directions("cpu", 64)[0].reshape(4, 16, -1)
        s = Steering(a, 0, None)
        d = a.sample(x)
        args = x, d.action, d.log_prob, d.value, d.value*0, d.value.bool(), x[-1]
        params = [p.detach().clone() for p in a.model.parameters()]
        with patch("gpu_actor.MAX_KL", -1.):
            self.assertEqual(a.update(*args, steering=s, epochs=1)["epochs"],0)
        self.assertFalse(a.optimizer.state)
        for p, old in zip(a.model.parameters(), params):
            torch.testing.assert_close(p, old)
        result = a.update(*args, steering=s, epochs=1)
        self.assertEqual(result["epochs"], 1)
        self.assertLessEqual(result["kl"], .025)
        self.assertEqual(a.optimizer.state[a.model[0].weight]["step"].item(), 1+WARM_STEPS)
        self.assertEqual(a.driver.steps, 1)
