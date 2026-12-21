"""PPO must train the same action distribution that each field sampled."""
from copy import deepcopy
import multiprocessing
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import Mock

import numpy as np
import torch

from neural_features import INPUTS
from neural_model import Agent, imitation_loss, log_probs
from neural_ppo import CudaGradients, Rollout, collect, combine, learn, objective
from neural_rollouts import _Shard


class Field:
    def __init__(self, lane, seats):
        self.lane, self.learner_count = lane, seats

    def observations(self):
        return [np.zeros(INPUTS, np.float32)] * self.learner_count

    def act_team(self, commands):
        return [0.] * len(commands), False, [[-1]*8 for _ in commands]


class TemperatureTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(195)
        self.agent = Agent()
        self.fields = [Field("matches", 2), Field("fundamentals", 1),
                       Field("situations", 3), Field("mechanics", 1), Field("mixed", 1)]

    def test_default_reproduces_sampling_and_only_two_lanes_are_tempered(self):
        for noise in (None, np.random.default_rng(8).gumbel(size=(7, 8, 8, 3)).astype(np.float32)):
            def sample(**options):
                torch.manual_seed(54)
                return collect(self.agent, self.fields, 7, None, lambda: None, noise, **options)
            plain, unit, cool = sample(), sample(match_temperature=1.), sample(match_temperature=.5)
            for key in vars(plain):
                np.testing.assert_array_equal(getattr(plain, key), getattr(unit, key))
            np.testing.assert_array_equal(cool.temperature, np.tile([.5, .5, 1, .5, .5, .5, 1, 1], 7))
            keep = cool.temperature == 1
            np.testing.assert_array_equal(cool.actions[keep], plain.actions[keep])
            self.assertTrue((cool.actions[~keep] != plain.actions[~keep]).any())
            x, actions = torch.from_numpy(cool.states), torch.from_numpy(cool.actions)
            policy, values, _ = self.agent(x)
            expected, _ = log_probs(policy / torch.from_numpy(cool.temperature)[:, None, None], actions)
            if noise is None:
                actual = torch.from_numpy(cool.old_logp)
                np.testing.assert_array_equal(cool.returns, plain.returns)
            else:
                actual = cool.targets(self.agent, x, actions)[0]
                np.testing.assert_array_equal(cool.logits[keep], plain.logits[keep])
            torch.testing.assert_close(actual, expected)
            with self.assertRaises(ValueError):
                sample(match_temperature=0.)

    def test_time_major_shared_buffers_keep_per_seat_temperatures(self):
        for batched in (False, True):
            parts = []
            for fields in (self.fields[:2], self.fields[2:]):
                seats = sum(f.learner_count for f in fields)
                noise = np.zeros((5, seats, 8, 3), np.float32) if batched else None
                batch = collect(self.agent, fields, 5, None, lambda: None, noise, match_temperature=.75)
                shard = _Shard(multiprocessing.get_context("spawn"), seats, 10, batched)
                shard.write(batch, 5)
                parts.append(shard.view(5))
            result = combine(parts, 5)
            np.testing.assert_array_equal(result.temperature, np.tile([.75, .75, 1, .75, .75, .75, 1, 1], 5))

    def test_likelihood_and_entropy_are_tempered_while_imitation_and_values_are_unscaled(self):
        x = torch.randn(13, INPUTS)
        policy, values, _ = self.agent(x)
        t = torch.tensor([.65, 1.] * 5)
        actions = torch.zeros(10, 8, dtype=torch.long)
        teacher = torch.ones(13, 8, dtype=torch.long)
        old, entropy = log_probs(policy[:10] / t[:, None, None], actions)
        loss, drift = objective(self.agent, x, actions, old.detach(), values[:10].detach() + .5,
                                torch.ones(10), teacher, None, None, (.16, 0., 0.), temperature=t)
        self.assertAlmostEqual(drift.item(), 0.)
        expected = (-1. - .0008 * entropy.mean() + .125
                    + .16 * imitation_loss(policy[:10], teacher[:10])
                    + .32 * imitation_loss(policy[10:], teacher[10:]))
        torch.testing.assert_close(loss, expected)

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_graph_reuses_live_temperatures_through_shuffle_and_verification(self):
        fast = self.agent.cuda()
        eager = deepcopy(fast)
        graphs = CudaGradients(fast)
        optimizers = [torch.optim.Adam(model.parameters(), lr=2e-5, fused=True) for model in (eager, fast)]
        rng = np.random.default_rng(45)
        x = rng.normal(size=(512, INPUTS)).astype(np.float32)
        y = np.zeros((512, 8), np.int64)
        data = Mock()
        data.sample.return_value = x, y, np.zeros((512, 14), np.float32)
        for seed, temperature in enumerate((.55, .85, 1.)):
            t = rng.choice([temperature, 1.], size=512).astype(np.float32)
            with torch.no_grad():
                policy, values, _ = eager(torch.from_numpy(x).cuda())
                old, _ = log_probs(policy / torch.from_numpy(t).cuda()[:, None, None], torch.from_numpy(y).cuda())
            rollout = Rollout(x, y, old.cpu().numpy(), values.cpu().numpy() + .1, np.ones(512, np.float32), y, t)
            for model, optimizer, capture in zip((eager, fast), optimizers, (None, graphs), strict=True):
                torch.manual_seed(seed)
                result = learn(model, optimizer, rollout, data, Random(seed), 5, "cuda", lambda: None,
                               epochs=1, practice=(x[:5], y[:5]), gradients=capture)
                self.assertEqual(result, (2, 256))
            if not seed:
                regular, verified = graphs.graph, graphs.verified.graph
                self.assertIsNotNone(regular)
                self.assertIsNotNone(verified)
            self.assertIs(regular, graphs.graph)
            self.assertIs(verified, graphs.verified.graph)
            for a, b in zip(eager.parameters(), fast.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
