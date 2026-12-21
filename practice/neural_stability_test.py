"""Exercise rollout, checkpoint and LAN boundaries of the averaged policy."""
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

import lan_models
from neural_features import INPUTS
from neural_live import driver_path, load_approved
from neural_model import Agent, load_tensors, log_probs, save_tensors
from neural_ppo import Rollout, learn, objective
from neural_stability import HALF_LIFE, START, PlayingPolicy, rate
from neural_train import Trainer


class StabilityTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.home / "neural"

    def test_warmup_and_mature_rate(self):
        self.assertEqual(rate(0), rate(START))
        self.assertGreater(rate(START), rate(50_000))
        self.assertGreater(rate(50_000), rate(100_000))
        self.assertEqual(rate(500_000), 5e-5)
        learner = Agent()
        average = PlayingPolicy(learner, None)
        with torch.no_grad():
            learner.actor.bias.fill_(1)
            average.update(learner, START)
            self.assertEqual(average.checkpoint(), {})
            self.assertIs(average.candidate(learner), learner)
            learner.actor.bias.fill_(3)
            average.update(learner, START + 1)
        self.assertEqual(average.model.actor.bias[0].item(), 2)
        self.assertEqual(learner.actor.bias[0].item(), 3)
        self.assertFalse(average.model.actor.bias.requires_grad)

    def test_migration_uses_only_consecutive_matching_milestones(self):
        learner = Agent()
        checkpoint = dict(generation=100_073, counts={"revision_start": 90_000})
        for i in range(5):
            state = {**learner.state_dict(), "actor.bias": torch.full_like(learner.actor.bias, i)}
            lan_models.retain(self.root, 100_000 - i * 2500, state)
        policy = PlayingPolicy(learner, checkpoint, self.root)
        self.assertEqual(policy.milestones, (100_000, 97_500, 95_000, 92_500, 90_000))
        self.assertEqual(policy.model.actor.bias[0].item(), 2)
        policy.update(learner, 100_074)
        torch.testing.assert_close(policy.model.actor.bias,
                                   torch.lerp(torch.full_like(learner.actor.bias, 2), learner.actor.bias,
                                              1 - .5 ** (1 / HALF_LIFE)))
        checkpoint["counts"]["revision_start"] += 1
        self.assertEqual(PlayingPolicy(learner, checkpoint, self.root).samples, 0)
        checkpoint["counts"]["revision_start"] = 1
        (self.root / "lan/history/97500.npz").write_bytes(b"bad")
        self.assertEqual(PlayingPolicy(learner, checkpoint, self.root).samples, 0)
        restored = PlayingPolicy(learner, dict(generation=100_074, **policy.checkpoint()), self.root)
        self.assertEqual(restored.milestones, policy.milestones)
        self.assertTrue(torch.equal(restored.model.actor.bias, policy.model.actor.bias))

    def test_optimizer_follows_raw_but_lan_and_evaluation_follow_average(self):
        def trainer():
            t = Trainer(self.home, "cpu", lambda: False, fields=3, horizon=8)
            self.addCleanup(t.rollouts.close)
            return t

        t = trainer()
        t.counts["generation"] = 110_025
        t.agent.actor.bias.sum().backward()
        t.optimizer.step()
        with torch.no_grad():
            t.agent.actor.bias.add_(1)
        t.playing.update(t.agent, 110_025)
        t.save()
        raw = t.agent.actor.bias.detach()
        avg = t.playing.model.actor.bias
        self.assertFalse(torch.equal(raw, avg))
        self.assertTrue(torch.equal(load_tensors(self.root / "candidate.pt")["agent"]["actor.bias"], avg))
        self.assertTrue(torch.equal(load_tensors(t.checkpoint)["agent"]["actor.bias"], raw))
        g, weights = load_approved(driver_path(self.root / "exhibition.npz"))
        self.assertEqual(g, 110_025)
        np.testing.assert_array_equal(weights["actor.bias"], avg.numpy())
        exported = {label: w for _, _, label, w in lan_models._checkpoints(self.root)}
        np.testing.assert_array_equal(exported["Training"]["actor.bias"], avg.numpy())
        r = trainer()
        self.assertEqual(r.optimizer.param_groups[0]["lr"], 5e-5)
        self.assertTrue(torch.equal(r.agent.actor.bias, raw))
        self.assertTrue(torch.equal(r.playing.model.actor.bias, avg))
        self.assertTrue(torch.equal(r.optimizer.state[r.agent.actor.bias]["exp_avg"],
                                    t.optimizer.state[t.agent.actor.bias]["exp_avg"]))
        record = load_tensors(r.checkpoint)
        record["playing"]["actor.bias"][0] = float("nan")
        save_tensors(r.checkpoint, record)
        with self.assertRaisesRegex(ValueError, "playing average"):
            load_tensors(r.checkpoint)

    def test_repair_rows_are_additional_and_off_policy(self):
        agent = Agent()
        data, examples, repairs = Mock(), Mock(), Mock()
        data.sample.return_value = None
        examples.sample.side_effect = lambda n: (np.ones((n, INPUTS), np.float32), np.zeros((n, 8), np.int64))
        repairs.sample.side_effect = lambda n, rng: (np.full((n, INPUTS), 2, np.float32), np.ones((n, 8), np.int64))
        x, y = torch.randn(6, INPUTS), torch.zeros(6, 8, dtype=torch.long)
        with torch.no_grad():
            logits, value, _ = agent(x)
            old = log_probs(logits, y)[0]
        rollout = Rollout(x.numpy(), y.numpy(), old.numpy(), value.numpy(), np.ones(6, np.float32), y.numpy())
        metrics = Counter()
        with patch("neural_ppo.objective", wraps=objective) as seen:
            steps, imitated = learn(agent, torch.optim.Adam(agent.parameters(), lr=0.), rollout, data,
                                    Random(), 40000, "cpu", lambda: None, minibatch=3, epochs=2,
                                    examples=examples, repairs=repairs, replay_metrics=metrics)
        self.assertEqual((steps, imitated, metrics["repair_used"]), (4, 0, 32))
        for call in seen.call_args_list:
            _, states, actions, old, returns, advantage, labels, *_ = call.args
            self.assertEqual([len(t) for t in (actions, old, returns, advantage)], [3] * 4)
            self.assertEqual((len(states), len(labels)), (75, 75))
            self.assertTrue((states[3:67] == 1).all() and (states[67:] == 2).all())
            self.assertTrue((labels[3:67] == 0).all() and (labels[67:] == 1).all())
