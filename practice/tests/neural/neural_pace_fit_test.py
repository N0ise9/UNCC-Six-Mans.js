"""Gameplay can learn to center the wheel without rewarding straight-line driving."""
from copy import deepcopy
from math import pi
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
import torch

from arena import Car, Frame
from neural_features import POSITION, observe
from neural_model import Agent, log_probs
from neural_ppo import CudaGradients, Rollout, learn, objective, pace_loss


def run_up(n):
    me = Car(1, 0, (0, -1700, 17), (0, 850, 0), pi/2, 45.)
    frame = observe(Frame(0., me, (), (0, 0, 93.), (0., 0., 0.)))
    inputs = torch.from_numpy(np.tile(frame, (n, 2)))
    teacher = torch.tensor([[2, 1, -1, -1, -1, -1, 1, -1]]).repeat(n, 1)
    return inputs, teacher


class PaceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_real_intercept_and_assigned_lanes_teach_opposite_turns_and_releases(self):
        inputs, teacher = run_up(3)
        # The ball is straight ahead of all seats. Both support assignments
        # require turning instead. Their visible lanes must take precedence.
        inputs[1:, POSITION][:, 14:19] = torch.tensor([[.8, -.6, -1., .6, .4],
                                                       [.8, .6, 1., .6, .4]])
        teacher[1:, 1] = torch.tensor([0, 2])
        teacher[1:, 6] = 0
        scores = torch.zeros(3, 8, 3, requires_grad=True)
        pace_loss(scores, inputs, teacher).backward()
        g = scores.grad
        self.assertFalse(g[:, [0, 2, 3, 4, 5, 7]].any())
        self.assertEqual(g[:, 1].argmin(1).tolist(), [1, 0, 2])
        self.assertEqual(g[:, 6].argmin(1).tolist(), [1, 0, 0])
        self.assertTrue((g[1:, 1, 1] > 0).all())
        self.assertTrue((g[1:, 6, 1] > 0).all())
        self.assertAlmostEqual(g[0, 1, 1].item(), 2 * g[1, 1, 0].item())
        self.assertAlmostEqual(g[0, 6, 1].item(), 1.5 * g[1, 6, 0].item())

    def test_ambiguous_actions_and_unobserved_buttons_stay_masked(self):
        inputs, teacher = run_up(14)
        inputs[0, 3] = 1   # kickoff
        inputs[1, 35] = 0  # airborne
        inputs[2, 36] = 1  # demolished
        inputs[3, 21] = 160/5200  # wall
        teacher[4, 0] = 0
        teacher[5, 5] = 1
        teacher[6, 7] = 1
        routes = inputs[:, POSITION]
        routes[7, 11] = .1  # close touch
        routes[8, 8] = -.5  # facing away
        routes[9, 8:11] = torch.tensor([.8, .6, 1.])  # bad straight and boost labels
        teacher[10, 1] = 0  # contradicts the turn
        routes[10, 10] = 1.
        inputs[10, 34] = 0
        teacher[11:, 1] = -1
        routes[11, 12] = .99  # already near maximum closing speed
        routes[12, 12] = -.3
        teacher[13, 6] = -1
        scores = torch.randn(14, 8, 3, requires_grad=True)
        loss = pace_loss(scores, inputs, teacher)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertFalse(scores.grad.any())

    def test_sparse_labels_keep_fixed_weight_and_do_not_spill_into_demonstrations(self):
        x, teacher = run_up(9)
        teacher[1:8] = -1
        model = Agent()
        logits, values, _ = model(x)
        single = pace_loss(logits[:1], x[:1], teacher[:1])
        self.assertGreater(single.item(), 0.)
        action = logits[:8].argmax(-1)
        old, _ = log_probs(logits[:8], action)
        args = model, x, action, old, values[:8], torch.ones(8), teacher, None, None
        original, drift = objective(*args, (.16, .08, 0., .04))
        changed, after = objective(*args, (.16, .08, 0., .04, .04))
        torch.testing.assert_close(changed - original, .04 * single / 8)
        torch.testing.assert_close(after, drift)

    def test_learn_only_enables_pace_for_gameplay(self):
        x, teacher = run_up(16)
        model = Agent()
        opt = torch.optim.SGD(model.parameters(), lr=0.)
        data = Mock()
        data.sample.return_value = None
        y = np.zeros((16, 8), dtype=np.int64)
        empty = np.zeros(16, dtype=np.float32)
        rollout = Rollout(x.numpy(), y, empty, empty, empty, teacher.numpy())
        for gameplay in (False, True):
            with patch("neural_ppo.pace_loss", wraps=pace_loss) as call:
                learn(model, opt, rollout, data, Random(0), 100, "cpu", lambda: None,
                      epochs=1, gameplay=gameplay)
                self.assertEqual(call.call_count, int(gameplay))

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_captured_graph_reuses_changing_masks(self):
        model = Agent().cuda()
        eager = deepcopy(model)
        capture = CudaGradients(model)
        x, teacher = run_up(384)
        x, teacher = x.cuda(), teacher.cuda()
        with torch.no_grad():
            policy, value, _ = model(x[:256])
            y = policy.argmax(-1)
            old, _ = log_probs(policy, y)
        weights = torch.tensor([.16, .08, 0., .04, .04], device="cuda")
        for n in (0, 176, 256):
            x[:n, 35] = 0
            args = (x, y, old, value, torch.zeros_like(old), teacher[:256], teacher[256:], x[256:, :14],
                    weights, teacher[:0], torch.ones_like(old))
            self.assertIsNotNone(capture.run(args))
            if not n:
                graph = capture.graph
            self.assertIs(graph, capture.graph)
            eager.zero_grad(set_to_none=True)
            objective(eager, *args)[0].backward()
            torch.nn.utils.clip_grad_norm_(eager.parameters(), .5)
            for a, b in zip(model.parameters(), eager.parameters(), strict=True):
                torch.testing.assert_close(a.grad, b.grad)
