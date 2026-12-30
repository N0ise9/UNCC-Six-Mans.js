"""CPU checks for league policy scaling and unscaled critic returns."""
import unittest
from unittest.mock import patch

import torch

from gpu_actor import Actor, _opponent_advantages
from gpu_moves import Choices
from match_moves import STATE, Strategy


class LeagueAdvantages(unittest.TestCase):
    def test_balance_both_self_teams_against_one_champion_opponent(self):
        ids = torch.tensor([0]*8 + [1]*4 + [2]*2 + [3]*2)
        signal = torch.tensor([-1., 1.]*8)
        result, shares = _opponent_advantages(signal, ids, balance_champion=True)
        torch.testing.assert_close(result, signal * torch.tensor([.75]*8 + [1.5]*4 + [1.]*4))
        self.assertEqual(result[:8].abs().sum(), result[8:12].abs().sum())
        self.assertAlmostEqual(float(shares[2]), 200./float(result.square().sum()), places=4)
        self.assertEqual(result.abs().sum(), signal.abs().sum())
        ids[:14] = 0
        ids[14:] = 1
        capped, _ = _opponent_advantages(signal, ids, balance_champion=True)
        self.assertEqual(capped.abs().max(), 2.)
        self.assertAlmostEqual(float(capped.abs().sum()), 16., places=5)
        missing, _ = _opponent_advantages(signal, ids*0, balance_champion=True)
        torch.testing.assert_close(missing, signal)

    def test_frequent_concessions_do_not_set_every_opponents_scale(self):
        # One quarter of decisions, but 75% of globally centered squared GAE.
        opponent = torch.tensor([[0, 0, 1, 1], [3, 3, 2, 2]])
        raw = torch.tensor([[-1., 1., -1., 1.], [-1., 1., -3., 3.]])
        result, shares = _opponent_advantages(raw, opponent)
        torch.testing.assert_close(result, raw.flatten().sign())
        torch.testing.assert_close(shares, torch.tensor([25., 75., 25.]))

    def test_local_centering_and_both_noise_floors(self):
        groups = torch.tensor([0, 0, 2, 2])
        raw = torch.tensor([2., 4., -110., 90.])
        scaled, _ = _opponent_advantages(raw, groups)
        torch.testing.assert_close(scaled[:2], torch.tensor([-2., 2.])/raw.std(unbiased=False))
        torch.testing.assert_close(scaled[2:], torch.tensor([-1., 1.]))
        quiet = torch.tensor([-.003, .003, 0., 0.])
        scaled, _ = _opponent_advantages(quiet, groups)
        torch.testing.assert_close(scaled, quiet/.03)
        scaled, shares = _opponent_advantages(torch.ones(4), groups)
        torch.testing.assert_close(scaled, torch.zeros(4))
        torch.testing.assert_close(shares, torch.tensor([50., 0., 0.]))

    def test_ignore_rival_and_frozen_controls_but_preserve_critic_targets(self):
        actor = Actor(0, "cpu", None)
        x = torch.zeros(2, 4, actor.inputs)
        draw = actor.sample(x, generator=torch.Generator().manual_seed(123))
        terminal = torch.ones_like(draw.value, dtype=torch.bool)
        learner = terminal.clone()
        learner[0, 2] = learner[1, 3] = False
        raw = terminal.clone()
        raw[0, 3] = False
        opponent = torch.tensor([[2, 0, 2, 2], [0, 0, 2, 0]], dtype=torch.uint8)
        errors = torch.tensor([[3., -1., 9000., 50.], [0., 1., -3., -9000.]])
        rewards = errors + draw.value
        # Reject the step so the final value loss uses the untouched critic.
        with patch("gpu_actor.MAX_KL", -1.):
            result = actor.update(x, draw.action, draw.log_prob, draw.value, rewards,
                                  terminal, x[-1], opponent=opponent, learner_mask=learner,
                                  policy_mask=raw, epochs=1)
        self.assertEqual(result["decisions"], 6)
        self.assertEqual(result["rawDecisions"], 5)
        self.assertAlmostEqual(result["nextoPolicyRowsPct"], 40.)
        self.assertAlmostEqual(result["nextoAdvantageBeforePct"], 90.)
        expected = torch.nn.functional.smooth_l1_loss(draw.value[learner], rewards[learner])
        self.assertAlmostEqual(result["valueLoss"], expected.item(), places=5)

    def test_chosen_movements_count_as_decisions_alongside_direct_controls(self):
        actor = Actor(0, "cpu", None)
        actor.driver.strategy = Strategy("cpu")
        x = torch.zeros(2, 2, actor.inputs)
        draw = actor.sample(x, generator=torch.Generator().manual_seed(712))
        terminal = torch.ones_like(draw.value, dtype=torch.bool)
        opponent = torch.tensor([[0, 2], [0, 2]])
        raw = opponent == 0
        moves = torch.zeros(2, 2, Choices.width)
        moves[..., 0] = 1.
        features = torch.cat((x[..., :STATE], moves[..., 1:12]), -1)
        moves[..., 12:26] = actor.driver.strategy.model(features).detach()
        result = actor.update(x, draw.action, draw.log_prob, draw.value,
                              torch.tensor([[-1., -2.], [1., 2.]]), terminal, x[-1],
                              policy_mask=raw, movements=moves, opponent=opponent,
                              midpoint=(x, draw.action, draw.log_prob, raw), epochs=1)
        self.assertEqual(result["nextoPolicyRowsPct"], 50.)
        self.assertEqual(result["moveChosen"], 2)
        self.assertEqual(result["fineDecisions"], 2)
        self.assertEqual(result["moveUpdates"], 1)

    def test_one_opponent_matches_previous_update_and_rejects_invalid_ids(self):
        actor = Actor(0, "cpu", None)
        other = Actor(0, "cpu", actor.driver.state())
        gen = torch.Generator().manual_seed(123)
        x = torch.randn(3, 4, actor.inputs, generator=gen)
        x[..., -8:] = 0.
        draw = actor.sample(x, generator=gen)
        args = (x, draw.action, draw.log_prob, draw.value, torch.randn(3, 4, generator=gen),
                torch.ones(3, 4, dtype=torch.bool), x[-1])
        ids = torch.ones(3, 4, dtype=torch.int64)
        for bad in (ids.float(), ids.bool(), ids[:1], -ids, ids*4):
            with self.assertRaisesRegex(ValueError, "opponent"):
                actor.update(*args, opponent=bad, epochs=1)
        legacy = actor.update(*args, epochs=1)
        grouped = other.update(*args, opponent=ids, epochs=1)
        self.assertNotIn("nextoPolicyRowsPct", legacy)
        self.assertEqual(grouped["nextoPolicyRowsPct"], 0.)
        self.assertEqual(grouped["epochs"], 1)
        for a, b in zip(actor.model.parameters(), other.model.parameters(), strict=True):
            torch.testing.assert_close(a, b)
