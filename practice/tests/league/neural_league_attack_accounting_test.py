"""Reward loops that span several contacts in the same attack."""
from unittest import TestCase

import torch

from tests.league.neural_league_attack_test import next_ball
from tests.league.neural_league_outcomes_test import Play
from tests.league.neural_league_passing_test import Pitch
from tests.league.neural_league_rewards_test import part


class AttackAccounting(TestCase):
    def test_light_graze_of_existing_shot_has_no_immediate_or_delayed_bonus(self):
        for team in (0, 1):
            p = Play(2, n=2)
            sign, actor = 1-2*team, team*2+1
            p.x[..., 10] = .64
            p.x[..., 4] = 1.
            p.x[..., 21] = .1
            p.f.ball[:, 4] = sign*1800.
            # Only the second car materially accelerates the scoring path.
            speed = sign*torch.tensor([2000., 2350.])
            next_ball(p, sign*3600., speed, actor)
            for key in ("touch", "boost"):
                self.assertEqual(float(part(p, key)[0, actor]), 0.)
                self.assertGreater(float(part(p, key)[1, actor]), 0.)
            for _ in range(9):
                next_ball(p, p.f.ball[:, 1]+speed/15., speed)
            p.stop.fill_(True)
            goals = torch.zeros_like(p.f.scores)
            goals[:, team] = 1.
            p.pay(delta=goals)
            self.assertEqual(float(part(p, "speed")[0, actor]), 0.)
            self.assertGreater(float(part(p, "speed")[1, actor]), 0.)
            self.assertTrue((part(p, "team")[:, actor] == 6.).all())

    def test_repeated_backboard_hits_share_one_rebound_until_turnover(self):
        for size in (1, 2, 3):
            for team in (0, 1):
                with self.subTest(size=size, team=team):
                    p = Play(size)
                    side, sign = team*size, 1-2*team
                    p.f.ball[:, 0] = 1130.  # Outside the posts.
                    def hit(seat):
                        next_ball(p, sign*4600., sign*1550., seat)
                    def rebound(seat):
                        next_ball(p, sign*4990., -sign*1000.)
                        next_ball(p, sign*4820., -sign*1000.)
                        hit(seat)
                        return float(part(p, "rebound").sum())

                    hit(side)
                    self.assertAlmostEqual(rebound(side), .06)
                    self.assertEqual(rebound(side), 0.)
                    self.assertEqual(rebound(side+size-1), 0.)
                    # An opponent controlling the ball releases the budget.
                    rival = (1-team)*size
                    p.f.cars[:, rival, :3] = p.f.ball[:, :3]
                    next_ball(p, sign*4600., 0., rival)
                    for _ in range(3):
                        next_ball(p, sign*4600., 0.)
                    self.assertTrue(p.reward.held[0, 1-team])
                    hit(side)
                    self.assertAlmostEqual(rebound(side+size-1), .06)
                    p.stop.fill_(True)
                    p.pay()
                    self.assertFalse(p.reward.attack.rebounded.any())

    def test_same_passer_cannot_reclaim_delivery_as_part_of_a_later_assist(self):
        for size in (2, 3):
            for team in (0, 1):
                with self.subTest(size=size, team=team):
                    p = Pitch(size, team)
                    p.send()
                    p.check(p.b, speed=2200., passed=p.a)
                    # An unopposed second pass by the original sender,
                    # followed by a finish, in the same attacking sequence.
                    p.f.ball[:, 4] = p.sign*500.
                    p.send()
                    p.check(p.b, speed=2300.)
                    self.assertFalse(p.state.reception.any())
                    p.check(goal=team, assisted=p.a, value=.32)
                    self.assertFalse(p.state.passed.any())
