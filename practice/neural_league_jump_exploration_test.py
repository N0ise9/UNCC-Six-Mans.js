"""Check causal jump exploration at both 30 Hz decision boundaries."""
from unittest import TestCase
from unittest.mock import Mock

import torch
from torch.distributions import kl_divergence

from gpu_actor import Actor, INPUTS, _log_prob
from match_policy import BASE_WIDTH


class JumpExploration(TestCase):
    def setUp(self):
        self.actor = Actor(0, "cpu", None)
        self.actor.set_exploration(.24)
        self.rng = torch.Generator().manual_seed(581)
        x = self.x = torch.zeros(16, INPUTS)
        x[:, 2] = 17./2050.
        x[:, 3] = 1150./2300.
        x[:, 11:13] = 1.
        x[:, 15] = 420./8200.
        x[:, 17] = 220./2050.
        x[:, 21] = .4/3.
        x[:, 24] = 280./2050.
        x[:, 25] = .7/4.

    def test_launch_only_for_reachable_high_balls_or_fast_contests(self):
        a, x = self.actor, self.x
        # First a high opportunity, then a near-simultaneous ground race.
        x[1:6, 24] = 93./2050.
        x[1:6, 17] = 76./2050.
        x[1:6, 25] = .15/4.
        x[1:5, 58] = 1.
        x[2, 3] = -1.  # moving away
        x[3, 69] = 1.  # demolished rival
        x[4, 25] = .7/4.
        x[6, 13] = 1.  # kickoff
        x[7, 14] = 1.  # already touched
        x[8, 21] = 1.  # unreachable
        x[9, 16] = 2000./10400.
        x[10, 17] = 910./2050.
        x[11, -12] = 1.  # already held
        x[12, BASE_WIDTH + 36] = 1.  # demolished
        x[13, 11:13] = 0.
        x[14, 24] = 93./2050.
        x[15, 15] = -2100./8200.
        self.assertIsNone(a._jump_temperature(x))
        before = a.actions(x)
        out = a.model(x)
        norm, buttons = a._distribution(out)
        a.league_jumps = True
        same, varied = a._distribution(out, jump=a._jump_temperature(x))
        torch.testing.assert_close(a.actions(x), before, atol=0., rtol=0.)
        torch.testing.assert_close(same.loc, norm.loc)
        torch.testing.assert_close(same.scale, norm.scale)
        torch.testing.assert_close(varied.logits[:, 1:], buttons.logits[:, 1:])
        torch.testing.assert_close(varied.logits[2:], buttons.logits[2:])
        self.assertTrue((varied.probs[:2, 0] > buttons.probs[:2, 0]).all())
        self.assertTrue((varied.probs[:2, 0] < .1).all())

    def test_sustain_early_rise_and_explore_nearby_dodge_after_release(self):
        a, x = self.actor, self.x[:9]
        a.league_jumps = True
        x[:, 11] = 0.
        x[:, 2] = 55./2050.
        x[:, 5] = 300./2300.
        x[:5, -12] = 1.
        x[1, 5] = -.1
        x[2, 2] = 250./2050.
        x[3, 13] = 1.
        x[4, 15] = 1400./8200.
        x[6, 12] = 0.
        x[7, 15] = 850./8200.
        x[8, 3] = -1.
        out = a.model(x)
        p = a._distribution(out, jump=a._jump_temperature(x))[1].probs[:, 0]
        base = a._distribution(out)[1].probs[:, 0]
        self.assertGreater(p[0], p[5])
        self.assertGreater(p[5], base[5])
        self.assertLess(p[0], .5)
        mask = torch.arange(len(x)) % 5 != 0
        torch.testing.assert_close(p[mask], base[mask])
        # The first 30 Hz reading after a real launch can still be grounded.
        x[0, 11] = 1.
        x[0, 2] = 27./2050.
        x[0, 5] = 308./2300.
        self.assertGreater(a._jump_temperature(x)[0], 0.)
        x[0, 5] = 0.
        self.assertEqual(a._jump_temperature(x)[0], 0.)

    def test_saturated_logits_keep_sign_and_finite_gradients(self):
        a, x = self.actor, self.x
        a.league_jumps = True
        a.set_exploration(.1)
        x[::2, 13] = 1.
        out = torch.full((16, 14), 1.e4)
        out[8:] *= -1.
        out.requires_grad_()
        logits = a.driver._distribution(out)[1].logits
        law = a._distribution(out, jump=a._jump_temperature(x))[1]
        self.assertTrue(((law.logits >= 0.) == (logits >= 0.)).all())
        self.assertTrue(((law.probs > 0.) & (law.probs < 1.)).all())
        (law.entropy() + law.log_prob(torch.ones_like(logits))).sum().backward()
        self.assertTrue(out.grad.isfinite().all())

    def test_ppo_checks_both_sample_laws_and_measures_joint_kl(self):
        a = self.actor
        a.league_jumps = True
        a.chunk = 5  # Force slicing after rival rows are excluded.
        x = self.x.view(8, 2, INPUTS)
        x[::2, :, 21] = 1.
        first = a.sample(x, generator=self.rng)
        mx = x.clone()
        mx[..., 193] = 1.
        mx[..., 11] = 0.
        mx[..., 5] = .15
        mx[..., -17:-9] = first.controls
        second = a.sample(mx, generator=self.rng)
        learner = torch.ones_like(first.value, dtype=torch.bool)
        learner[:, 1] = False
        enabled = learner.clone()
        enabled[2, 0] = False
        done = torch.zeros_like(learner)
        args = (x, first.action, first.log_prob, first.value, first.action[..., 0], done, x[-1])
        mid = (mx, second.action, second.log_prob, enabled)

        @torch.no_grad()
        def law(z):
            return a._distribution(a.model(z), jump=a._jump_temperature(z))

        one, two = law(x), law(mx)
        torch.testing.assert_close(first.log_prob, _log_prob(one, first.action))
        torch.testing.assert_close(second.log_prob, _log_prob(two, second.action))
        wrong = _log_prob(a._distribution(a.model(mx)), second.action).detach()
        with self.assertRaisesRegex(ValueError, "Stale"):
            a.update(*args, midpoint=(mx, second.action, wrong, enabled), learner_mask=learner)
        a.league_jumps = False
        with self.assertRaisesRegex(ValueError, "Stale"):
            a.update(*args, learner_mask=learner)
        a.league_jumps = True
        a.jump_practice = Mock()
        result = a.update(*args, epochs=1, midpoint=mid, learner_mask=learner)
        a.jump_practice.backward.assert_not_called()
        self.assertEqual(result["epochs"], 1)
        self.assertEqual(result["fineDecisions"], 7)
        first_kl = sum(kl_divergence(p, q).sum(-1) for p, q in zip(one, law(x)))
        mid_kl = sum(kl_divergence(p, q).sum(-1) for p, q in zip(two, law(mx)))
        self.assertAlmostEqual(result["kl"], (first_kl + enabled*mid_kl)[learner].mean().item(), places=6)

    def test_reduced_variance_preserves_decisions_and_both_ppo_passes_use_the_recorded_law(self):
        a, x = self.actor, self.x.view(4, 4, INPUTS)
        # Use the league rate. The generic actor's higher initial rate can
        # trigger the early stop on this tiny batch before the second pass.
        for group in a.optimizer.param_groups:
            group["lr"] = 1.e-5/2
        a.league_jumps = True
        a.chunk = 5
        quiet = torch.arange(4).expand(4, -1) == 1
        live = torch.arange(4).expand(4, -1) != 3
        first = a.sample(x, generator=self.rng, quiet=quiet)
        mid = x.clone()
        mid[..., -17:-9] = first.controls
        mid[..., 193] = 1.
        second = a.sample(mid, generator=self.rng, quiet=quiet)
        def law(obs, mask):
            return a._distribution(a.model(obs), quiet=mask, jump=a._jump_temperature(obs))
        with torch.no_grad():
            old = law(x, quiet)
            old_mid = law(mid, quiet)
            normal = law(x, None)
            torch.testing.assert_close(old[0].loc, normal[0].loc)
            torch.testing.assert_close(old[0].scale[quiet], .55*normal[0].scale[quiet])
            torch.testing.assert_close(old[0].scale[~quiet], normal[0].scale[~quiet])
            torch.testing.assert_close(old[1].probs[~quiet], normal[1].probs[~quiet])
            self.assertTrue(((old[1].probs >= .5) == a.actions(x)[..., 5:].bool()).all())
            self.assertTrue(((old[1].probs > 0.) & (old[1].probs < 1.)).all())
        args = (x, first.action, first.log_prob, first.value, first.action[..., 0],
                torch.zeros_like(live), x[-1])
        midpoint = (mid, second.action, second.log_prob, live)
        with self.assertRaisesRegex(ValueError, "Stale"):
            a.update(*args, midpoint=midpoint, learner_mask=live)
        with self.assertRaisesRegex(ValueError, "mask"):
            a.update(*args, midpoint=midpoint, learner_mask=live, quiet=quiet.float())
        before = a.driver.steps
        result = a.update(*args, midpoint=midpoint, learner_mask=live, quiet=quiet, epochs=2)
        self.assertEqual(result["epochs"], 2)
        self.assertEqual(a.driver.steps, before+1)
        self.assertEqual(result["decisions"], int(live.sum()))
        self.assertEqual(result["fineDecisions"], int(live.sum()))
        with torch.no_grad():
            change = sum(kl_divergence(p, q).sum(-1) for prior, obs in ((old, x), (old_mid, mid))
                         for p, q in zip(prior, law(obs, quiet)))
            self.assertAlmostEqual(result["kl"], max(change[live].mean(),change[quiet].mean()).item(),
                                   delta=.00001)
