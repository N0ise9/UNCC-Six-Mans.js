"""A reversed success must not become an extra positive driving lesson."""
from types import SimpleNamespace
from unittest import TestCase

import torch

import league_execution as execution
from league_rewards import KEYS, score_change
from tests.league.neural_league_attack_test import next_ball
from tests.league.neural_league_outcomes_test import Play
from tests.league.neural_league_rewards_test import part
from tests.league.neural_league_sequences_test import FourRuns
from tests.league.neural_league_skill_practice_test import Attempts


class TransferCredit(TestCase):
    def test_delayed_confirmation_cannot_reward_a_demolished_car(self):
        for size in (1, 2, 3):
            for sign, actor in ((1, 0), (-1, size)):
                for kind in ("shot", "save"):
                    p = Play(size, 2)
                    if kind == "shot":
                        next_ball(p, 3150.*sign, 1800.*sign, actor)
                    else:
                        next_ball(p, -3150.*sign, -1800.*sign)
                        next_ball(p, -3260.*sign, 600.*sign, actor)
                    p.f.cars[0, actor, 18] = 1.
                    for i in range(2 if kind == "shot" else 5):
                        next_ball(p, p.f.ball[:, 1]+p.f.ball[:, 4]/15., p.f.ball[:, 4])
                        self.assertFalse((p.reward.credits[0, actor, 1:] > 0).any())
                    self.assertGreater(float(part(p, kind)[1, actor]), 0.)
                    p.stop.fill_(True)
                    p.pay(delta=torch.tensor([[1., 0.], [1., 0.]]))
                    torch.testing.assert_close(part(p, "team")[0], part(p, "team")[1])

    def test_goal_trading_is_neutral_for_both_sides_at_any_score(self):
        before = torch.cartesian_prod(torch.arange(13), torch.arange(13)).float()
        zero = torch.zeros_like(before)
        for delta in torch.eye(2):
            after = before+delta
            tied = before[:, 0] == before[:, 1]
            change = score_change(after, delta, zero)
            torch.testing.assert_close(change[tied][0], 6*delta-5*delta.flip(-1))
            restored = score_change(after+delta.flip(-1), delta.flip(-1), zero)
            torch.testing.assert_close(change+restored, zero)
            one = delta[None]
            win = score_change(one, one, one-one.flip(-1))
            torch.testing.assert_close(win, 8*one-7*one.flip(-1))

    def test_carry_budget_is_invariant_to_pace_and_charged_to_live_rivals_only(self):
        p = Play(3, 2)
        p.f.ball[:, 0] = p.f.cars[:, 0, 0] = 1800.
        p.f.ball[:, 1] = 900.
        p.f.cars[:, 0, 1] = 800.
        p.f.cars[:, 3, 18] = 1.
        speed = torch.tensor([300., 1200.])
        p.f.ball[:, 4] = p.f.cars[:, 0, 4] = speed
        p.pay(0)
        p.pay()
        p.pay()
        totals = torch.zeros(2)
        for tick in range(72):
            step = torch.where(tick < torch.tensor([72, 18]), speed/15., 0.)
            p.f.ball[:, 1] += step
            p.f.cars[:, 0, 1] += step
            p.pay()
            carry = part(p, 'possession')+part(p, 'pressure')
            self.assertFalse(carry[:, 1:4].any())
            torch.testing.assert_close(carry[:, 4:], -.5*carry[:, :1].expand(-1, 2))
            totals += carry[:, 0]
        torch.testing.assert_close(totals, torch.full_like(totals, .06*1.2+.07*.24))

    def test_only_low_reserve_pickups_pay(self):
        p = Play(2)
        p.x[0, :, 10] = torch.tensor([0., .29, .30, .85])
        p.f.events = torch.zeros(1, 4, 7)
        p.f.events[..., 3] = 12.
        p.pay()
        torch.testing.assert_close(part(p, 'pickup'), torch.tensor([[.0003, .0003, 0., 0.]]))

    def test_long_own_shot_never_becomes_its_own_save(self):
        for size in (1, 2, 3):
            for side in (0, 1):
                seat, sign = side*size, 2*side-1
                p = Play(size, 2)
                p.f.ball[:, 4] = sign*1200.
                p.pay(seat)
                p.x[:, 0, 19] = sign*.2
                for _ in range(48):
                    p.f.ball[:, 1] += sign*80.
                    p.pay()
                # The same car clears the first ball after 3.2 seconds.
                # In the second field the original shot actually goes in.
                p.f.ball[0, 4] = -sign*550.
                p.f.touched[0, seat] = 1.
                p.reward.step(p.f, p.f.scores, p.f.scores, p.stop, p.stop, p.x)
                self.assertFalse(part(p, "touch").any())
                p.x[0, 0, 19] = -sign*550./6000
                for _ in range(15):
                    p.f.ball[1, 1] += sign*80.
                    p.pay()
                    self.assertFalse(part(p, "save").any())
                p.stop[1] = True
                delta = torch.zeros_like(p.f.scores)
                delta[1, 1-side] = 1.
                p.pay(delta=delta)
                self.assertAlmostEqual(float(part(p, "ownGoal")[1, seat]), -.6)
                self.assertFalse(p.reward.fault.any())

    def test_rehearsal_uses_the_block_and_rejects_reversed_successes(self):
        count = 4
        rows, marks = [], []
        flags = torch.ones(count, dtype=torch.bool)
        for i in range(42):
            rows.append(SimpleNamespace(x=torch.zeros(count, 28), active=flags, refined=flags, terminal=~flags))
            touch = torch.zeros(1, count)
            credits = torch.zeros(1, count, len(KEYS))
            if i == 14:
                touch[0, 0] = 1.
            if i == 17:
                touch[0, 0] = 1.  # A second tap before the block is confirmed.
            if i == 19:
                credits[0, 0, KEYS.index("save")] = .3
            if 19 <= i <= 21:
                touch[0, i-18] = 1.
                credits[0, i-18, KEYS.index("shot")] = .15
            if i == 37:
                credits[0, 1, KEYS.index("shot")] = -.15
                credits[0, 2:, KEYS.index("ownGoal")] = -.6
            # Only the last driver's intervening goal should protect its hit.
            marks.append(execution.evidence(SimpleNamespace(touched=touch), credits, torch.tensor([False])))
            if i == 24:
                marks[-1][0, 3, 3] = True
        end, seats = execution.select(rows, marks, ~flags)
        self.assertEqual(dict(zip(seats.tolist(), end.tolist())), {0:14, 3:21})

    def test_spoiled_shot_is_neither_a_skill_pass_nor_a_winning_sequence(self):
        a = Attempts("attack")
        a.forward(0)
        a.pay(0, 22, "shot", .15)
        self.assertEqual(a.score()[0], (4, 1))
        a.touches[25, 0, 0] = True
        a.pay(0, 39, "shot", -.15)
        outcome, _, bonus, _ = a.score()
        self.assertEqual(outcome, (4, 0))
        self.assertFalse(bonus.any())
        # A later team goal still counts on the scoreboard, but cannot
        # certify this failed individual drill or promote the approach.
        a.scores[-1, 0] = 1.
        self.assertEqual(a.score()[0], (4, 0))

        q = FourRuns()
        q.touches[21, 0, 0] = True
        q.pay(21, 0, "touch", .03)
        q.pay(23, 0, "shot", .15)
        q.scores[80, 1:] = -1.
        self.assertTrue(q.selected())
        q.touches[27, 0, 0] = True
        q.pay(41, 0, "shot", -.15)
        self.assertFalse(q.selected())
        q.scores[46, 0] = 1.
        self.assertFalse(q.selected())
