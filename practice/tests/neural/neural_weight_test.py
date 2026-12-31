"""Replay quality affects supervised updates only, including captured CUDA work."""
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from neural_data import REPLAY_WEIGHTS, ReplayData, _compile
from tests.neural.neural_data_test import recording
from neural_features import INPUTS
from neural_model import Agent, imitation_loss, log_probs
from neural_ppo import CudaGradients, replay_loss, warm_start


class ReplayWeightTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_source_is_only_a_supervision_weight(self):
        self.assertEqual(REPLAY_WEIGHTS, {"pro": 1., "ssl": .95, "elite": .65})
        clips = [recording(source=source) for source in REPLAY_WEIGHTS]
        _, plain = _compile(clips)
        count, weighted = _compile(clips, weighted=True)
        self.assertEqual(count, 3)
        for a, b in zip(plain, weighted, strict=True):
            np.testing.assert_array_equal(a, b[:, :a.shape[1]])
            np.testing.assert_array_equal(a[1:], a[:-1])
        np.testing.assert_allclose(weighted[2][:, 14], [1., .95, .65])
        self.assertEqual(_compile([recording(source="unknown")], weighted=True), (0, None))

    def test_weighted_warm_start_leaves_validation_unweighted(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "cache.json"
        path.write_text(json.dumps(dict(version=1, train=[recording(source="ssl")],
                                        check=[recording(source="elite")])), encoding="utf-8")
        data = ReplayData(path)
        agent = Agent()
        with patch("neural_ppo.replay_loss", wraps=replay_loss) as loss:
            n = warm_start(agent, torch.optim.SGD(agent.parameters(), lr=.01), data,
                           Random(7), "cpu", lambda: None, batches=1)
        self.assertEqual(n, 256)
        torch.testing.assert_close(loss.call_args.args[3][:, 14], torch.full((256,), .95))
        self.assertEqual(data.sample(3, Random())[2].shape, (3, 14))
        self.assertEqual(data.sample(3, Random(), held=True)[2].shape, (3, 14))
        self.assertEqual(data.intent_check()[1].shape, (1, 14))

    def test_all_three_gradient_terms_scale_per_example_and_keep_unknowns_masked(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            logits = torch.randn(4, 8, 3, device=device, requires_grad=True)
            forecast = torch.randn(4, 24, device=device, requires_grad=True)
            labels = torch.zeros((4, 8), device=device, dtype=torch.long)
            labels[1, 2:] = -1
            labels[3, :] = -1
            future = torch.zeros((4, 14), device=device)
            future[2, 11:] = -1
            future[3, 9:] = -1
            reference = (imitation_loss(logits, labels)
                         + .4 * F.smooth_l1_loss(forecast[:, :9], future[:, :9])
                         + .55 * imitation_loss(forecast[:, 9:].reshape(4, 5, 3), future[:, 9:].long()))
            torch.testing.assert_close(replay_loss(logits, labels, forecast, future), reference)
            base = torch.autograd.grad(reference, (logits, forecast))
            for values in ([1., .95, .65, .65], [.65] * 4):
                weights = torch.tensor(values, device=device).unsqueeze(-1)
                loss = replay_loss(logits, labels, forecast, torch.cat((future, weights), dim=1))
                da, df = torch.autograd.grad(loss, (logits, forecast))
                torch.testing.assert_close(da, base[0] * weights.unsqueeze(-1))
                torch.testing.assert_close(df, base[1] * weights)
                torch.testing.assert_close(da[3], torch.zeros_like(da[3]))
                torch.testing.assert_close(df[3, 9:], torch.zeros_like(df[3, 9:]))

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_captured_update_refreshes_weights_without_recapture(self):
        agent = Agent().cuda()
        graph = CudaGradients(agent)
        x = torch.randn(384, INPUTS, device="cuda")
        actions = torch.zeros(256, 8, dtype=torch.long, device="cuda")
        with torch.no_grad():
            policy, values, _ = agent(x[:256])
            old, _ = log_probs(policy, actions)
        future = torch.zeros(128, 15, device="cuda")
        batch = (x, actions, old, values, torch.zeros_like(values), actions,
                 actions[:128], future, torch.tensor((0., .008, 0.), device="cuda"))
        future[:, 14] = 1.
        graph.run(batch)
        self.assertIsNotNone(graph.graph)
        first = graph.graph
        grad = agent.future.bias.grad.clone()
        future[:, 14] = .65
        graph.run(batch)
        self.assertIs(graph.graph, first)
        torch.testing.assert_close(agent.future.bias.grad, grad * .65, atol=1e-6, rtol=1e-5)
