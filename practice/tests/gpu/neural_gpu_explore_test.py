"""Check tempered behavior, graph replay and mixed frozen/learned driving."""
import unittest
from unittest.mock import patch

import torch

from gpu_actor import Actor
from match_freedom import INPUTS, MAX_KL


class DeliberateExploration(unittest.TestCase):
    def setUp(self):
        self.actor = Actor(0, "cpu", None)
        self.rng = torch.Generator().manual_seed(98231)
        self.x = torch.randn((8, 4, INPUTS), generator=self.rng)
        self.x[..., -8:] = 0.

    def test_schedule_preserves_deterministic_control_and_full_support(self):
        actor = self.actor
        x = self.x
        fixed = actor.actions(x)
        address = actor._scale.data_ptr()
        out = actor.model(x)
        axes, buttons = actor.driver._distribution(out)
        for update, scale in ((0, .40), (128, .29), (256, .18), (1000, .18)):
            self.assertAlmostEqual(actor.schedule_exploration(update), scale)
            self.assertEqual(actor._scale.data_ptr(), address)
            torch.testing.assert_close(actor.actions(x), fixed, rtol=0, atol=0)
            narrowed, sharp = actor._distribution(out)
            torch.testing.assert_close(narrowed.loc, axes.loc)
            torch.testing.assert_close(narrowed.scale, axes.scale * scale)
            self.assertTrue((sharp.probs < buttons.probs).all())
            self.assertTrue((sharp.probs > 0.).all())
        actor.set_exploration(.10)
        extreme = torch.tensor([-1., 1.]).view(2, 1) * torch.full((2, 14), 1e4)
        extreme.requires_grad_()
        axes, buttons = actor._distribution(extreme)
        self.assertTrue((axes.scale > 0.).all())
        self.assertTrue(((buttons.probs > 0.) & (buttons.probs < 1.)).all())
        (axes.entropy().sum() + buttons.entropy().sum()).backward()
        self.assertTrue(extreme.grad.isfinite().all())

    def test_tempered_likelihood_including_saturated_inputs(self):
        actor = self.actor
        actor.anchor(actor.model.state_dict())
        with torch.no_grad():
            actor.model[-1].bias[0] = 3.
            actor.model[-1].bias[11] = 1.
        scale = actor.set_exploration(.32)
        draw = actor.sample(self.x, generator=self.rng)
        self.assertTrue((draw.action[..., 0] > 1.).any())
        axes, buttons = actor.driver._distribution(actor.model(self.x))
        law = torch.distributions.Normal(axes.loc, axes.scale * scale)
        prob = (.5 * scale * buttons.probs
                + (1. - .5 * scale) * torch.sigmoid(buttons.logits / scale))
        logp = law.log_prob(draw.action[..., :5]).sum(-1)
        logp += torch.distributions.Bernoulli(probs=prob).log_prob(draw.action[..., 5:]).sum(-1)
        torch.testing.assert_close(logp, draw.log_prob)
        args = (self.x, draw.action, draw.log_prob, draw.value, torch.ones_like(draw.value),
                torch.zeros_like(draw.value, dtype=torch.bool), self.x[-1])
        actor.set_exploration(1.)
        with self.assertRaisesRegex(ValueError, "Stale"):
            actor.update(*args)
        actor.set_exploration(scale)
        info = actor.update(*args)
        self.assertLessEqual(info["kl"], MAX_KL)
        self.assertEqual(info["rawDecisions"], draw.value.numel())
        self.assertEqual(info["exploration"], scale)
        self.assertGreater(info["epochs"], 0)
        self.assertGreater(info["parentKL"], 0)
        self.assertGreater(info["expectedButtonMismatchPct"], 0)

    def test_bad_schedules(self):
        for level in (0., 1.01, float("nan"), True, None):
            with self.assertRaises(ValueError):
                self.actor.set_exploration(level)
        for step, decay in ((0, 0), (-1, 1), (2.3, 10)):
            with self.assertRaises(ValueError):
                self.actor.schedule_exploration(step, decay=decay)

    def test_rehearsal_edges_and_immutable_verified_targets(self):
        actor = self.actor
        x = torch.zeros((1, 8, INPUTS), dtype=torch.float16)
        x[..., 10:12] = 1.
        x[0, 1:3, -12] = 1.  # Held, then released.
        y = torch.zeros((1, 8, 8))
        y[..., 1] = .65
        y[0, [0, 1, 3], 5] = 1.
        self.assertEqual(actor.rehearse(None), 0)
        self.assertEqual(actor.rehearse(dict(states=x, actions=y)), 8)
        x.zero_()
        y.zero_()
        initial = actor.retention_metrics()
        self.assertEqual(initial["retentionJumpPresses"], 2)
        self.assertEqual(initial["retentionJumpPressMatches"], 0)
        self.assertEqual(initial["retentionJumpReleases"], 1)
        self.assertEqual(initial["retentionJumpReleaseMatches"], 1)
        self.assertEqual(initial["retentionJumpQuietMatches"], 4)
        self.assertEqual(initial["retentionQuietMatches"], 20)
        self.assertAlmostEqual(initial["retentionSteerMAE"], .65, places=5)
        # A zero-return terminal batch has no policy or value signal.
        # A change in the steering mean must come from verified commands.
        state = torch.zeros_like(self.x)
        draw = actor.sample(state, generator=self.rng)
        metrics = actor.update(state, draw.action, draw.log_prob, draw.value,
                               torch.zeros_like(draw.value), torch.ones_like(draw.value).bool(),
                               state[-1])
        self.assertEqual(metrics["retentionSamples"], 8)
        self.assertLess(metrics["retentionLoss"], initial["retentionLoss"])
        self.assertLess(metrics["retentionSteerMAE"], initial["retentionSteerMAE"])
        self.assertLessEqual(metrics["kl"], MAX_KL)
        self.assertEqual(metrics["valueLoss"], 0.)
        self.assertEqual(metrics["decisions"], draw.value.numel())

    def test_rehearsal_rejects_invalid_labels_and_handles_full_memory(self):
        actor = self.actor
        x = torch.zeros((64, 8, INPUTS), dtype=torch.float16)
        y = torch.zeros((64, 8, 8))
        self.assertEqual(actor.rehearse(dict(states=x, actions=y)), 512)
        self.assertEqual(actor.retention_metrics()["retentionSamples"], 512)
        y[0, 0, 5] = .2
        with self.assertRaises(ValueError):
            actor.rehearse(dict(states=x, actions=y))
        with self.assertRaises(ValueError):
            actor.rehearse(dict(states=x, actions=y[0]))
        with self.assertRaises(ValueError):
            actor.rehearse(dict(states=x[:1].expand(65, -1, -1), actions=y[:1].expand(65, -1, -1)))

    def test_mask_keeps_critic_while_removing_frozen_action_gradients(self):
        actor = self.actor
        actor.schedule_exploration(0)
        actor.chunk = 7
        draw = actor.sample(self.x, generator=self.rng)
        done = torch.ones_like(draw.value, dtype=torch.bool)
        allowed = done.clone()
        allowed[:3] = False
        rewards = torch.linspace(-.4, .4, done.numel()).view_as(draw.value)
        # Terminal transitions isolate normalization from preceding rewards.
        # Compare actual loss gradients before clipping and optimizer effects.
        def run(x, action, logp, value, reward, mask):
            with patch("torch.nn.utils.clip_grad_norm_"), patch.object(actor.optimizer, "step"):
                metrics = actor.update(x, action, logp, value, reward, torch.ones_like(value).bool(),
                                       x[-1], epochs=1, policy_mask=mask)
            return metrics, actor.model[-1].bias.grad.clone()

        baseline, grad = run(self.x[3:], draw.action[3:], draw.log_prob[3:], draw.value[3:],
                             rewards[3:], None)
        rewards[:3] = 1e3
        draw.log_prob[:3] = -100.
        draw.action[:3] = 1.
        mixed, masked_grad = run(self.x, draw.action, draw.log_prob, draw.value, rewards, allowed)
        self.assertEqual(mixed["rawDecisions"], baseline["decisions"])
        self.assertEqual(mixed["decisions"], done.numel())
        for key in ("policyLoss", "entropy", "clipPct", "expectedButtonMismatchPct"):
            self.assertAlmostEqual(mixed[key], baseline[key], places=4)
        torch.testing.assert_close(grad[:-1], masked_grad[:-1], atol=1e-5, rtol=1e-5)
        self.assertGreater(abs(float(grad[-1] - masked_grad[-1])), .1)
        self.assertGreater(mixed["valueLoss"], baseline["valueLoss"])

    def test_no_raw_decisions_skip_optimizer(self):
        actor = self.actor
        draw = actor.sample(self.x, generator=self.rng)
        done = torch.zeros_like(draw.value, dtype=torch.bool)
        args = (self.x, draw.action, draw.log_prob, draw.value, draw.value + 1., done, self.x[-1])
        for invalid in (done[..., 0], done.float()):
            with self.assertRaisesRegex(ValueError, "policy mask"):
                actor.update(*args, policy_mask=invalid)
        metrics = actor.update(*args, policy_mask=done)
        self.assertEqual(metrics["rawDecisions"], 0)
        self.assertEqual(metrics["epochs"], 0)
        self.assertFalse(actor.optimizer.state)
        self.assertEqual(actor.driver.steps, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph check")
    def test_one_graph_tracks_multiple_schedule_values(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            actor = Actor(0, "cuda", None)
            x = torch.zeros(2048, INPUTS, device="cuda")
            for _ in range(3):
                actor.sample(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                row = actor.sample(x)
            graph.replay()
            original = row.action[:, 1].std().item()
            actor.set_exploration(.20)
            graph.replay()
            self.assertAlmostEqual(row.action[:, 1].std().item() / original, .20, delta=.035)
            self.assertLess(row.action[:, 6].mean().item(), .15)


if __name__ == "__main__":
    unittest.main()
