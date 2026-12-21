"""Exercise real learner gradients, optimizer integrity and driver parity."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

import torch

from neural_features import INPUTS
from neural_health import PARTS, changed, probe, validate
from neural_model import Agent
from neural_ppo import objective


class HealthTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.agent = Agent()
        self.actor = deepcopy(self.agent)
        self.opt = torch.optim.Adam(self.agent.parameters())
        self.x = torch.randn(32, INPUTS, generator=torch.Generator().manual_seed(43))*.1

    def test_detect_stale_worker_without_changing_the_policy(self):
        worker = self.actor.action_logits(self.x).detach().numpy()
        rollout = SimpleNamespace(states=self.x.numpy(), logits=worker)
        audit = probe(self.agent, self.actor, rollout, "cpu")
        self.assertEqual((audit["workerMatches"], audit["driverMatches"]), (32, 32))
        other = (worker[9, 0].argmax()+1) % 3
        worker[9, 0, :] = -100
        worker[9, 0, other] = 100
        self.assertEqual(probe(self.agent, self.actor, rollout, "cpu")["workerMatches"], 31)
        self.assertFalse(any(changed(self.agent, self.actor).values()))
        rollout.states[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            probe(self.agent, self.actor, rollout, "cpu")

    def test_gradient_reaches_each_branch_and_corrupt_adam_is_rejected(self):
        policy, value, future = self.agent(self.x)
        self.opt.zero_grad()
        (policy[..., :2].square().mean()+value.square().mean()+future.square().mean()).backward()
        self.opt.step()
        validate(self.agent, self.opt)
        self.assertEqual(changed(self.agent, self.actor), dict.fromkeys(PARTS, True))
        state = self.opt.state[self.agent.actor.weight]
        state["exp_avg_sq"][0, 0] = -1
        with self.assertRaises(ValueError):
            validate(self.agent, self.opt)
        state["exp_avg_sq"] = torch.zeros(1)
        with self.assertRaises(ValueError):
            validate(self.agent, self.opt)

    def test_empty_rows_do_not_increase_strength_of_single_correction(self):
        labels = torch.full((5, 8), -1, dtype=torch.long)
        labels[1, 0] = 2
        def loss(n):
            return objective(self.agent, self.x[:1+n], torch.zeros(1, 8, dtype=torch.long), torch.zeros(1),
                             torch.zeros(1), torch.zeros(1), labels[:1+n], None, None,
                             torch.tensor([0., 0., 0., .004*n, 0.]))[0].item()
        self.assertAlmostEqual(loss(1), loss(4), places=6)
        self.assertGreater(loss(1), loss(0))
