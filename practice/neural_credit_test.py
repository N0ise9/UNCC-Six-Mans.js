"""Parallel rollout credit must match the sequential reference per seat."""
from unittest import TestCase, skipUnless

import numpy as np
import torch

from neural_features import INPUTS
from neural_model import Agent, log_probs
from neural_ppo import Experience, advantages, combine, device_advantages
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
                expected = advantages(rewards, values, terminals.astype(np.float32), bootstrap)
                args = [torch.tensor(a, device=device) for a in (rewards, values, terminals, bootstrap)]
                actual = device_advantages(*args)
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
