"""CPU parity checks for the experimental GPU driver and rollout optimizer."""
from dataclasses import astuple
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from gpu_actor import Actor, advantages
from gpu_fields import LIBRARY
import gpu_train
from gpu_validate import evaluate
from match_freedom import DirectLearner, INPUTS, MAX_KL, Path as Trajectory, _batch, sample


class GPUActorTest(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.home = Path(sandbox.name)
        self.path = self.home / "match" / "training.pt"
        self.path.parent.mkdir()
        self.reference = DirectLearner("cpu")
        self.generator = torch.Generator().manual_seed(12345)
        with torch.no_grad():
            head = self.reference.model[-1]
            head.weight.normal_(std=.09, generator=self.generator)
            head.bias[0] = 3.
            head.bias[10:13] = torch.tensor([3., 0., 2.5])
        self.data = dict(report=dict(generation=5, stage=7, freedom=dict(
            autonomous=dict(ready=True, updates=0))), independent=dict(autonomous=self.reference.state()))
        torch.save(self.data, self.path)
        self.actor = Actor.from_checkpoint(self.home, "cpu")
        self.x = torch.randn((7, 3, 2, INPUTS), generator=self.generator)
        self.x[..., -8:] = 0.
        self.x[0, :, :, 13] = 1.
        self.x[0, :, :, 26] = 0.

    def test_controls_match_individual_cpu_driver(self):
        self.assertEqual(self.actor.generation, 5)
        self.assertEqual(self.actor.inputs, INPUTS)
        expected = []
        weights = self.reference.export()
        for row in self.x.reshape(-1, INPUTS).numpy():
            controls, _ = sample(weights, row, None)
            expected.append(astuple(controls))
        actual = self.actor.actions(self.x)
        self.assertEqual(actual.shape, (7, 3, 2, 8))
        np.testing.assert_allclose(actual.reshape(-1, 8).numpy(), expected, atol=1e-6)
        self.assertFalse(actual.requires_grad)

    def test_flex_rivals_cannot_affect_policy_critic_or_advantage_scaling(self):
        other = Actor.from_checkpoint(self.home, "cpu")
        draw = self.actor.sample(self.x, generator=self.generator)
        live = torch.ones_like(draw.value, dtype=torch.bool)
        live[:3, 0] = False
        live[3:, 1] = False
        done = torch.zeros_like(live)
        reward = torch.randn(draw.value.shape, generator=self.generator)
        args = (self.x, draw.action, draw.log_prob, draw.value)
        with self.assertRaisesRegex(ValueError, "mid-game"):
            self.actor.update(*args, reward, done, self.x[-1], learner_mask=live, epochs=1)
        done[2, :2] = True
        for actor, rival_reward in ((self.actor, 1.e4), (other, -1.e4)):
            result = actor.update(*args, reward.masked_fill(~live, rival_reward), done, self.x[-1],
                                  learner_mask=live, epochs=1)
            self.assertEqual(result["decisions"], int(live.sum()))
        for a, b in zip(self.actor.model.parameters(), other.model.parameters()):
            torch.testing.assert_close(a, b)

    def test_latent_action_likelihood_and_isolated_update(self):
        original = self.path.read_bytes()
        fixed = self.actor.actions(self.x)
        draw = self.actor.sample(self.x, generator=self.generator)
        self.assertFalse(draw.action.requires_grad)
        self.assertTrue((draw.action.abs() > 1.).any())
        torch.testing.assert_close(draw.controls, draw.action.clamp(-1., 1.))
        out = self.reference.model(self.x)
        axes, buttons = self.reference._distribution(out)
        expected = (axes.log_prob(draw.action[..., :5]).sum(-1)
                    + buttons.log_prob(draw.action[..., 5:]).sum(-1))
        torch.testing.assert_close(draw.log_prob, expected)
        torch.testing.assert_close(draw.value, out[..., -1])
        self.assertEqual(draw.log_prob.shape, self.x.shape[:-1])
        self.actor.chunk = 11  # force uneven accumulation
        rewards = torch.randn(draw.value.shape, generator=self.generator)
        done = torch.zeros_like(rewards, dtype=torch.bool)
        done[2, 0] = True
        args = (draw.log_prob, draw.value, rewards, done, self.x[-1])
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.actor.update(self.x, draw.controls, *args)
        metrics = self.actor.update(self.x, draw.action, *args)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertEqual(metrics["decisions"], draw.value.numel())
        self.assertLessEqual(metrics["kl"], MAX_KL)
        self.assertFalse(torch.equal(self.actor.actions(self.x), fixed))
        self.assertEqual(self.path.read_bytes(), original)
        torch.testing.assert_close(Actor.from_checkpoint(self.home, "cpu").actions(self.x), fixed)

    def test_advantages_match_worker_paths(self):
        rng = np.random.default_rng(113)
        weights = self.reference.export()
        rewards = torch.randn(self.x.shape[:-1], generator=self.generator)
        done = torch.rand(rewards.shape, generator=self.generator) < .3
        last = self.actor.values(self.x[0])
        actual = advantages(rewards, self.actor.values(self.x), done, last)
        for field in range(3):
            for car in range(2):
                path = Trajectory()
                path.next_value = float(last[field, car])
                for t, x in enumerate(self.x[:, field, car]):
                    _, record = sample(weights, x.numpy(), rng)
                    path.append((record, rewards[t, field, car], done[t, field, car]))
                expected = _batch([path], direct=True)[3][::-1]
                np.testing.assert_allclose(actual[:, field, car].numpy(), expected, atol=2e-6)

    def test_pass_budget_uses_original_rollout_and_counts_one_update(self):
        draw = self.actor.sample(self.x, generator=self.generator)
        rewards = torch.randn(draw.value.shape, generator=self.generator)
        inputs = (self.x, draw.action, draw.log_prob, draw.value, rewards,
                  torch.zeros_like(rewards, dtype=torch.bool), self.x[-1])
        for limit in (0, 5, True, 2.5):
            with self.assertRaisesRegex(ValueError, "budget"):
                self.actor.update(*inputs, epochs=limit)
        for cap, adaptive, rate, expected in ((3, False, 1.e-6, 3), (4, False, 1.e-6, 4),
                                               (4, True, 0., 2), (4, True, 1.e-6, 4)):
            with self.subTest(cap=cap, adaptive=adaptive, rate=rate):
                actor = Actor.from_checkpoint(self.home, "cpu")
                actor.chunk = 11
                actor.adaptive_passes = adaptive
                actor.optimizer.param_groups[0]["lr"] = rate
                before = actor.driver.steps
                row = actor.update(*inputs, epochs=cap)
                self.assertEqual(row["epochs"], expected)
                self.assertEqual(actor.driver.steps, before+1)
                self.assertLessEqual(row["kl"], MAX_KL)
                self.assertEqual(row["decisions"], draw.value.numel())

    def test_no_accepted_step_restores_weights_and_optimizer(self):
        draw = self.actor.sample(self.x, generator=self.generator)
        before = self.actor.actions(self.x)
        with patch("gpu_actor.MAX_KL", -1.):
            result = self.actor.update(self.x, draw.action, draw.log_prob, draw.value,
                                       torch.ones_like(draw.value), draw.value > 0., self.x[-1])
        self.assertEqual(result["epochs"], 0)
        self.assertEqual(result["kl"], 0.)
        self.assertEqual(self.actor.driver.steps, 0)
        self.assertFalse(self.actor.optimizer.state)
        torch.testing.assert_close(self.actor.actions(self.x), before, atol=0, rtol=0)

    def test_update_tracks_live_raw_ppo_on_the_same_decisions(self):
        x = self.x[:, 0, 0, :]
        rng = np.random.default_rng(89254)
        weights = self.reference.export()
        rewards = torch.randn(len(x), generator=self.generator)
        done = torch.tensor([False, True, False, False, False, True, True])
        path = Trajectory()
        for row, reward, terminal in zip(x, rewards, done):
            _, record = sample(weights, row.numpy(), rng)
            path.append((record, reward, terminal))
        action = torch.tensor(np.stack([r.action for r, _, _ in path]))
        with torch.no_grad():
            out = self.reference.model(x)
            axes, buttons = self.reference._distribution(out)
            logp = axes.log_prob(action[:, :5]).sum(-1) + buttons.log_prob(action[:, 5:]).sum(-1)
        expected = self.reference.update([path])
        result = self.actor.update(x, action, logp, out[:, -1], rewards, done, x[-1])
        for key in ("entropy", "valueLoss", "policyLoss", "clipPct"):
            self.assertAlmostEqual(expected[key], result[key], places=4)
        torch.testing.assert_close(self.actor.model(self.x), self.reference.model(self.x), atol=1e-5, rtol=1e-5)

    def test_timeout_bootstraps_only_the_pre_reset_value(self):
        rewards = torch.tensor([1., 2., 4., 8.])
        values = torch.tensor([3., 4., 5., 6.])
        done = torch.tensor([False, False, True, False])
        timeout = torch.tensor([False, True, True, False])
        bootstrap = torch.tensor([0., 9., 11., 0.])
        result = advantages(rewards, values, done, torch.tensor(10.), timeout=timeout,
                            timeout_value=bootstrap, gamma=1., lam=1.)
        torch.testing.assert_close(result, torch.tensor([9., 7., -1., 12.]))
        with self.assertRaises(ValueError):
            advantages(rewards, values, done, torch.tensor(10.), timeout=timeout)

    def test_rejects_checkpoint_counter_mismatch(self):
        self.data["report"]["freedom"]["autonomous"]["updates"] = 1
        torch.save(self.data, self.path)
        with self.assertRaisesRegex(ValueError, "stage 7"):
            Actor.from_checkpoint(self.home, "cpu")

    @unittest.skipUnless(LIBRARY.is_file() and torch.cuda.is_available(), "Optional native CUDA simulator")
    def test_saved_resume_keeps_frozen_parent_and_live_checkpoint(self):
        args = SimpleNamespace(run="test", fields=4, window=16, team_size=1, updates=2,
                               seed=1337, resume=False, parent=None)
        live = self.path.read_bytes()
        folder = self.home / "gpu-selfplay" / args.run
        with patch.object(gpu_train, "HOME", self.home), redirect_stdout(StringIO()):
            gpu_train.run(args)
            parent = (folder / "parent.pt").read_bytes()
            with self.assertRaises(FileExistsError):
                gpu_train.run(args)
            args.resume = True
            gpu_train.run(args)
        report = json.loads((folder / "status.json").read_text())
        self.assertEqual(report["update"], 4)
        self.assertEqual(report["seed"], 1339)
        self.assertEqual(report["totals"]["decisions"], 512)
        self.assertGreater(report["parentKL"], 0)
        self.assertEqual(live, self.path.read_bytes())
        self.assertEqual(parent, (folder / "parent.pt").read_bytes())

    def test_frozen_pair_in_rocketsim(self):
        parent = self.home / "parent.pt"
        candidate = self.home / "candidate.pt"
        torch.save(dict(generation=5, model=self.actor.model.state_dict()), parent)
        torch.save(dict(generation=6, model=self.actor.model.state_dict()), candidate)
        saved = (parent.read_bytes(), candidate.read_bytes())
        report = evaluate(candidate, parent, seeds=2, seconds=1, team_size=2)
        self.assertEqual(report["candidateGeneration"], 6)
        self.assertEqual(report["parentGeneration"], 5)
        self.assertEqual(report["windows"], 4)
        self.assertEqual(sum(report["candidatePairResults"].values()), 2)
        self.assertEqual(set(report["pairedStarts"]), set(report["byStart"]))
        for name in ("candidate", "parent"):
            self.assertEqual(report[name]["goals"],
                             sum(row[name+"Goals"] for row in report["byStart"].values()))
        self.assertEqual(report["candidate"]["goals"], report["parent"]["conceded"])
        self.assertEqual(report["candidate"]["motorTicks"], report["parent"]["motorTicks"])
        self.assertGreater(report["candidate"]["motorTicks"], 0)
        self.assertEqual(saved, (parent.read_bytes(), candidate.read_bytes()))


if __name__ == "__main__":
    unittest.main()
