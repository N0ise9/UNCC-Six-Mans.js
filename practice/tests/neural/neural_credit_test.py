"""Parallel rollout credit must match the sequential reference per seat."""
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
import torch

from neural_features import INPUTS
from neural_model import Agent, log_probs
from neural_play import GAMMA
from neural_ppo import Experience, advantages, collect, combine, device_advantages, learn, objective
from neural_rollouts import arrays, curriculum, exploration, partition, restore, rollout_actor


class DeviceCreditTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rollout_actor_follows_new_weights_and_all_seat_counts(self):
        actor = rollout_actor()
        for _ in range(2):
            original = Agent().eval()
            with torch.no_grad():
                original.actor.bias.normal_()
                original.future.weight.normal_()
                restore(actor, arrays(original.state_dict()))
                for n in (1, 3, 4, 5):
                    x = torch.randn(n, INPUTS)
                    x[:, 56:133:19] = 1
                    x[:, 55:133:19] = 0
                    torch.testing.assert_close(actor.action_logits(x), original(x)[0])

    def test_exploration_has_independent_draws_for_each_controller(self):
        groups = partition(12, 6)
        draws = exploration(groups, curriculum(groups), 128, "cpu")
        self.assertEqual([d.shape for d in draws], [(128, n, 8, 3) for n in (4, 2, 2, 4, 3, 3)])
        noise = np.concatenate(draws, axis=1)
        self.assertTrue(np.isfinite(noise).all())
        self.assertEqual(len(np.unique(noise[0], axis=0)), 18)

    def test_batched_targets_use_sampled_logits_and_correct_final_states(self):
        rng = np.random.default_rng(171)
        horizon = 13
        def shard(n):
            rows = horizon * n
            states = rng.normal(size=(rows, INPUTS)).astype(np.float32)
            # Deliberately different from the trainable policy. Recomputing
            # old probabilities from the current agent must fail this test.
            logits = rng.normal(size=(rows, 8, 3)).astype(np.float32)
            actions = logits.argmax(-1)
            return Experience(states, actions, logits, rng.normal(size=rows).astype(np.float32),
                              rng.random(rows) < .1, np.full_like(actions, -1), states[:n].copy())
        parts = [shard(n) for n in (2, 1, 4)]
        batch = combine(parts, horizon)
        agent = Agent().eval()
        refs = []
        with torch.no_grad():
            for part in parts:
                values = agent(torch.from_numpy(part.states))[1].view(horizon, -1).numpy()
                last = agent(torch.from_numpy(part.last))[1].numpy()
                old, _ = log_probs(torch.from_numpy(part.logits), torch.from_numpy(part.actions))
                adv = advantages(part.rewards.reshape(values.shape), values,
                                 part.terminals.reshape(values.shape).astype(np.float32), last)
                refs.append((old.view(horizon, -1).numpy(), adv + values, adv))
        old, returns, adv = (np.concatenate(cols, axis=1).flatten() for cols in zip(*refs))
        expected = old, returns, (adv - adv.mean()) / (adv.std() + 1e-6)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            x = torch.as_tensor(batch.states, device=device)
            actions = torch.as_tensor(batch.actions, device=device)
            for actual, reference in zip(batch.targets(agent.to(device), x, actions), expected, strict=True):
                self.assertFalse(actual.requires_grad)
                np.testing.assert_allclose(actual.cpu().numpy(), reference, atol=1e-5)

    def test_delayed_credit_stops_at_resets_and_never_changes_the_sampled_policy(self):
        # Both fields pay one seat after 2.4 s. Only the first field resets
        # halfway through. The second field has a teammate with no reward.
        class Field:
            lane = "matches"

            def __init__(self, offset, seats):
                self.offset, self.learner_count, self.tick = offset, seats, 0

            def observations(self):
                states = np.zeros((self.learner_count, INPUTS), np.float32)
                states[:, 0] = self.tick * 3 + self.offset + np.arange(self.learner_count)
                return states

            def act_team(self, controls):
                self.tick += 1
                reward = [float(self.tick == 37)] + [0.] * (self.learner_count - 1)
                done = self.tick == 37 or (self.offset == 0 and self.tick == 18)
                return reward, done, [[-1] * 8 for _ in controls]

        torch.manual_seed(981)
        agent = Agent().eval()
        with torch.no_grad():
            agent.value.weight.zero_()
            agent.value.bias.zero_()

        def sample(noise=None, **kwargs):
            torch.manual_seed(687)
            return collect(agent, [Field(0, 1), Field(1, 2)], 37, lambda field: None,
                           lambda: None, noise, match_temperature=.75, **kwargs)

        legacy, explicit, longer = sample(), sample(trace_decay=.96), sample(trace_decay=.986)
        for name in vars(legacy):
            np.testing.assert_array_equal(getattr(legacy, name), getattr(explicit, name))
        np.testing.assert_array_equal(longer.actions, legacy.actions)
        np.testing.assert_array_equal(longer.old_logp, legacy.old_logp)
        for batch, decay in ((legacy, .96), (longer, .986)):
            expected = (GAMMA * decay) ** np.arange(36, -1, -1)
            credit = batch.returns.reshape(37, 3)
            np.testing.assert_array_equal(credit[:18, 0], 0.)
            np.testing.assert_allclose(credit[18:, 0], expected[18:], rtol=2e-6)
            np.testing.assert_allclose(credit[:, 1], expected, rtol=2e-6)
            np.testing.assert_array_equal(credit[:, 2], 0.)

        # Feed the exact same draws to the batched path. Compare what learn
        # actually passes to PPO, including normalization and minibatch order.
        torch.manual_seed(687)
        noise = torch.stack([torch.empty(3, 8, 3).exponential_().log_() for _ in range(37)]).numpy()
        raw = sample(noise, trace_decay=.986)
        np.testing.assert_array_equal(raw.actions, longer.actions)
        data = Mock()
        data.sample.return_value = None
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            agent.to(device)
            optimizer = torch.optim.SGD(agent.parameters(), lr=0.)
            for batch, options in ((legacy, {}), (longer, {"trace_decay": .986})):
                with patch("neural_ppo.objective", wraps=objective) as seen:
                    learn(agent, optimizer, raw, data, None, 0, device, lambda: None, epochs=1, **options)
                _, states, actions, old, returns, adv, *_ = seen.call_args.args
                ids = states[:, 0].long().cpu().numpy()
                reference = combine([batch], 37)
                for actual, expected in ((actions, reference.actions), (old, reference.old_logp),
                                         (returns, reference.returns), (adv, reference.advantage)):
                    np.testing.assert_allclose(actual.cpu().numpy(), expected[ids], atol=1e-5)

    def test_invalid_trace_decay_is_rejected_before_sampling(self):
        for decay in (-.001, 1.001, float("nan")):
            with self.assertRaisesRegex(ValueError, "trace decay"):
                collect(None, [], 1, None, None, trace_decay=decay)

    def check_credit(self, device):
        rng = np.random.default_rng(1827)
        for horizon, seats in ((1, 1), (2, 3), (7, 4), (128, 18), (137, 9)):
            with self.subTest(horizon=horizon, seats=seats):
                shape = (horizon, seats)
                rewards = rng.normal(size=shape).astype(np.float32)
                values = rng.normal(size=shape).astype(np.float32)
                terminals = rng.random(shape) < .15
                terminals[:, 0] = False  # Full horizon including the bootstrap.
                bootstrap = rng.normal(size=seats).astype(np.float32)
                args = [torch.tensor(a, device=device) for a in (rewards, values, terminals, bootstrap)]
                for decay in (0., .96, .986, 1.):
                    expected = advantages(rewards, values, terminals.astype(np.float32), bootstrap, decay=decay)
                    actual = device_advantages(*args, decay=decay)
                    torch.testing.assert_close(actual, torch.tensor(expected, device=device), rtol=1e-5, atol=1e-5)

        # Consecutive resets, a reset at the final tick and an uninterrupted
        # seat should each include exactly the credit up to their own boundary.
        rewards = torch.tensor([[1., 1., 1.], [2., 2., 2.], [4., 4., 4.]], device=device)
        terminals = torch.tensor([[True, False, False], [True, False, False],
                                  [False, True, False]], device=device)
        bootstrap = torch.tensor([8., 16., 32.], device=device)
        credit = device_advantages(rewards, torch.zeros_like(rewards), terminals, bootstrap, gamma=1., decay=1.)
        expected = torch.tensor([[1., 7., 39.], [2., 6., 38.], [12., 4., 36.]], device=device)
        torch.testing.assert_close(credit, expected, rtol=0, atol=0)

    def test_parallel_credit_matches_reference_on_cpu(self):
        self.check_credit("cpu")

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_parallel_credit_matches_reference_on_cuda(self):
        self.check_credit("cuda")
