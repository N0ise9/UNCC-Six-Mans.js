"""Check direct inference against the commands actually executed in practice."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_actor import Actor, INPUTS
from league_transfer import KEYS, measure
from match_freedom import sample
from match_policy import BASE_WIDTH


def wave(seats=1):
    shape = (1, seats)
    x = torch.zeros(*shape, INPUTS)
    x[..., 2] = 17./2050.
    x[..., 3] = 1150./2300.
    x[..., 11:13] = 1.
    x[..., 15] = 420./8200.
    x[..., 17] = 220./2050.
    x[..., 21] = .4/3.
    x[..., 24] = 280./2050.
    flags = torch.ones(shape, dtype=torch.bool)
    return SimpleNamespace(x=x, mid_x=x.clone(), learner=flags.clone(), policy=flags.clone(),
                           alive=flags.clone(), mid_active=flags.clone(), terminal=~flags,
                           executed=torch.zeros(*shape, 8), mid_executed=torch.zeros(*shape, 8))


class Transfer(TestCase):
    def setUp(self):
        self.actor = Actor(0, "cpu", None)
        self.actor.league_jumps = True
        self.actor.set_exploration(.24)

    def test_controls_are_observed_at_both_decisions_without_sampling_again(self):
        b = wave(2)
        b.executed[0, 0, 5:] = torch.tensor([1., 0., 1.])
        b.mid_x[0, 0, -12] = 1.  # Hold a previous jump.
        b.mid_executed[0, 0, 5:] = torch.tensor([1., 1., 0.])
        b.mid_active[0, 1] = False
        b.mid_executed[0, 1] = 1.
        with torch.no_grad():
            self.actor.model[-1].bias[11] = 4.  # Deterministic boost only.
        before = torch.get_rng_state()
        tensors = {k: v.clone() for k, v in vars(b).items()}
        result = measure(self.actor, b)
        self.assertEqual(result, dict(commands=3, sampledJump=2, directJump=0, jumpAgreement=1,
                                      sampledBoost=1, directBoost=3, boostAgreement=1,
                                      sampledSlide=1, directSlide=0, slideAgreement=2,
                                      opportunities=2, sampledLaunch=1, directLaunch=0, launchAgreement=1))
        torch.testing.assert_close(torch.get_rng_state(), before)
        torch.testing.assert_close(vars(b), tensors)
        self.assertTrue(all(p.grad is None for p in self.actor.model.parameters()))

    def test_only_active_learner_raw_inputs_in_open_play(self):
        b = wave(6)
        b.x[0, 0, 13] = 1.
        b.learner[0, 1] = False
        b.terminal[0, 2] = True
        b.alive[0, 3] = False
        b.x[0, 4, BASE_WIDTH+19+17] = 1.
        b.policy[0, 5] = False
        b.executed.fill_(1.)
        b.mid_executed.fill_(1.)
        self.assertEqual(measure(self.actor, b), dict.fromkeys(KEYS, 0))

    def test_opportunity_excludes_holds_dodges_touched_and_unreachable_balls(self):
        b = wave(8)
        x = b.x[0]
        x[1:3, 24] = 93./2050.
        x[1, 58] = 1.  # A near-simultaneous ground challenge.
        x[3, -12] = 1.
        x[4, 11] = 0.
        x[5, 14] = 1.
        x[6, 21] = 1.
        x[7, 16] = 1400./10400.
        b.mid_active.zero_()
        b.executed[0, 1:, 5] = 1.
        with torch.no_grad():
            self.actor.model[-1].bias[10] = 6.
        result = measure(self.actor, b)
        self.assertEqual(result["commands"], 8)
        self.assertEqual((result["opportunities"], result["sampledLaunch"],
                          result["directLaunch"], result["launchAgreement"]), (2, 1, 2, 1))

    def test_midpoint_is_conditioned_on_actual_first_command_like_cpu_inference(self):
        b = wave()
        # A jump decision depending only on the previous boost button.
        with torch.no_grad():
            model = self.actor.model
            for p in model.parameters():
                p.zero_()
            model[0].weight[0, -11] = model[2].weight[0, 0] = 2.
            model[4].weight[10, 0] = 6.
        b.executed[..., 6] = 1.
        b.mid_x[..., -11] = 1.
        b.mid_executed[..., 5] = 1.
        driver = self.actor.driver.export()
        self.assertFalse(sample(driver, b.x[0, 0].numpy(), None)[0].jump)
        self.assertTrue(sample(driver, b.mid_x[0, 0].numpy(), None)[0].jump)
        stats = measure(self.actor, b)
        self.assertEqual((stats["directJump"], stats["jumpAgreement"]), (1, 2))
        self.assertEqual((stats["directLaunch"], stats["launchAgreement"]), (1, 2))
