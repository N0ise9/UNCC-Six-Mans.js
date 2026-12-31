"""A fast approach counts only when the play succeeds."""
from unittest import TestCase

import torch

from gpu_match import HZ
from tests.league.neural_league_outcomes_test import Play


class SpeedCredit(TestCase):
    def quiet(self, p, *seats):
        p.pay(*seats)
        self.assertFalse(p.reward.speed.any())

    def goal(self, p, team=0):
        p.stop.fill_(True)
        delta = torch.zeros_like(p.f.scores)
        delta[:, team] = 1.
        p.pay(delta=delta)
        return p.reward.speed

    def test_delayed_goal_uses_only_the_shooters_pre_contact_speed(self):
        for team in (0, 1):
            p = Play(n=3)
            sign = 1-2*team
            car = 2*team+1
            # Same shot in three fields. The slowest entrant has the fastest
            # post-impact velocity. A nearby teammate is fast in every field.
            p.x[:, car-1:car+1, 21] = 0.
            p.x[:, car-1, 4] = 1.
            p.x[:, car, 4] = torch.tensor([1., .8, 0.])
            p.f.cars[:, car, 4] = sign*torch.tensor([0., 500., 2300.])
            p.f.ball[:, 1] = sign*3300.
            p.f.ball[:, 4] = sign*1700.
            self.quiet(p, car)
            p.x[:, car, 4] = sign*p.f.cars[:, car, 4]/2300.
            for _ in range(HZ-1):
                p.f.ball[:, 1] += sign*1700./HZ
                self.quiet(p)
            speed = self.goal(p, team)
            self.assertAlmostEqual(speed[0, car].item(), .015)
            self.assertTrue(0. < speed[1, car] < speed[0, car])
            self.assertEqual(speed.count_nonzero().item(), 2)

    def test_failed_or_interrupted_attempt_cannot_claim_a_later_goal(self):
        for reason in ('miss', 'contested', 'turnover', 'restart', 'expired', 'own goal'):
            with self.subTest(reason=reason):
                p = Play()
                p.x[:, 0, 4] = 1.
                p.x[:, 0, 21] = 0.
                p.f.ball[:, 1] = 3300.
                p.f.ball[:, 4] = 1700.
                seats = {'miss': (), 'contested': (0, 2)}.get(reason, (0,))
                self.quiet(p, *seats)
                p.f.ball[:, 4] = 0.
                p.stop.fill_(reason == 'restart')
                self.quiet(p, *((2,) if reason == 'turnover' else ()))
                p.stop.fill_(False)
                if reason == 'expired':
                    for _ in range(2*HZ):
                        self.quiet(p)
                self.assertFalse(self.goal(p, int(reason == 'own goal')).any())

    def test_control_requires_three_intervals_and_cannot_pay_twice(self):
        p = Play()
        p.x[:, 0, 4] = 1.
        p.x[:, 0, 21] = 0.
        p.f.cars[:, 0, 0] = 120.
        p.f.cars[:, 0, 4] = p.f.ball[:, 4] = 1300.
        self.quiet(p, 0)
        self.quiet(p)
        p.pay()
        self.assertTrue(p.reward.held[0, 0])
        self.assertTrue(0. < p.reward.speed[0, 0] <= .015)
        self.assertEqual(p.reward.speed.count_nonzero().item(), 1)
        p.f.ball[:, 1] = 3300.
        p.f.ball[:, 4] = 2000.
        self.quiet(p, 0)
        self.assertFalse(self.goal(p).any())

    def test_save_needs_six_safe_intervals(self):
        p = Play(n=2)
        p.f.ball[:, 1] = -3300.
        p.f.ball[:, 4] = -1700.
        self.quiet(p)
        self.assertTrue(p.reward.threat[:, 1].all())
        p.x[:, 0, 19] = -1700./6000.
        p.x[:, 0, 4] = 1.
        p.x[:, 0, 21] = 0.
        p.f.ball[:, 4] = 800.
        self.quiet(p, 0)
        for _ in range(4):
            self.quiet(p)
        # Only the first field stays safe through the sixth interval.
        p.f.ball[1, 4] = -1700.
        p.pay()
        self.assertTrue(0. < p.reward.speed[0, 0] <= .015)
        self.assertEqual(p.reward.speed.count_nonzero().item(), 1)
        for _ in range(3):
            self.quiet(p)

    def test_followthrough_does_not_erase_the_block_or_reset_its_confirmation(self):
        p = Play()
        p.f.ball[:, 1] = -3300.
        p.x[:, 0, 19] = -1700./6000.
        p.x[:, 0, 4] = 1.
        p.f.ball[:, 4] = 800.
        self.quiet(p, 0)
        p.x[:, 0, 19] = 800./6000.
        p.x[:, 0, 4] = .2
        p.f.ball[:, 4] = 1000.
        self.quiet(p, 0)
        for _ in range(3):
            self.quiet(p)
        p.pay()
        self.assertAlmostEqual(p.reward.speed[0, 0].item(), .015)

    def test_another_players_control_cannot_pay_my_speed(self):
        p = Play()
        p.x[:, 0, 4] = 1.
        p.f.ball[:, 4] = 1000.
        self.quiet(p, 0)
        p.f.cars[:, 1, 0] = 120.
        p.f.cars[:, 1, 4] = 1000.
        self.quiet(p, 1)
        self.quiet(p)
        self.quiet(p)
        self.assertTrue(p.reward.held[0, 0])

    def test_leaving_the_play_cannot_reopen_a_paid_attempt(self):
        for secured in (True, False):
            p = Play()
            p.x[:, 0, 4] = 1.
            if secured:
                p.f.cars[:, 0, 0] = 120.
                p.f.cars[:, 0, 4] = p.f.ball[:, 4] = 1300.
                self.quiet(p, 0)
                self.quiet(p)
                p.pay()
                self.assertTrue(p.reward.speed[0, 0] > 0.)
            p.f.ball[:, 1] = 2500.
            p.f.ball[:, 4] = 1800.
            self.quiet(p, 0)
            for _ in range(HZ):
                self.quiet(p)
            self.assertEqual(bool(self.goal(p)[0, 0]), not secured)
