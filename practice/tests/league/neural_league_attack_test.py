"""Real reward steps, including the seats that must not share a bonus."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from gpu_observations import observe
from league_rewards import OFFENSE
from tests.league.neural_league_outcomes_test import Play
from tests.league.neural_league_rewards_test import part


def next_ball(p, y, vy, *cars):
    p.x[:, 0, 18:21] = p.f.ball[:, 3:6]/6000.
    p.f.ball[:, 1], p.f.ball[:, 4] = y, vy
    p.pay(*cars)


class AttackTests(TestCase):
    def test_no_touch_forecast_keeps_the_incoming_spin(self):
        p = Play(1)
        f = p.f
        f.ball[0, 3:] = torch.tensor([250., 750., 0., -4., 2., 1.])
        before = f.ball.clone()
        p.x = observe(f.cars, f.ball, torch.zeros(1, 34), torch.zeros(1, 2, 8))
        f.ball[0, 3:] *= -1
        with patch.object(p.reward.attack, "opportunity", wraps=p.reward.attack.opportunity) as compare:
            p.pay(0)
        torch.testing.assert_close(compare.call_args.args[1], before)
        torch.testing.assert_close(f.ball[:, 3:], -before[:, 3:])

    def test_near_post_save_uses_incoming_position_on_both_teams(self):
        # The defender moves the ball across the post, in either direction.
        # Only the incoming line determines whether this was a real save.
        for size in (1, 2, 3):
            for side in (0, 1):
                d, player, keeper = 1-2*side, side*size, (1-side)*size
                p = Play(size, 4)
                start = torch.tensor([720., 870., 720., 870.])*d
                p.f.ball[:, 0] = start
                p.f.cars[:, player, 0] = p.f.cars[:, keeper, 0] = start
                p.f.cars[:, player, 1] = 3950.*d
                p.f.cars[:, keeper, 1] = 4520.*d
                p.f.cars[:, player, 4] = 1500.*d
                p.f.cars[:, keeper, 4] = -1450.*d
                next_ball(p, 4200.*d, 2400.*d, player)
                next_ball(p, 4360.*d, 2400.*d)
                p.x[:, 0, 18:21] = p.f.ball[:, 3:6]/6000.
                p.f.ball[:, 0] = torch.tensor([870., 720., 720., 870.])*d
                p.f.ball[:, 3] = torch.tensor([3000., -3000., 3000., -3000.])*d
                p.f.ball[:, 4] = -800.*d
                p.pay(keeper)
                for _ in range(5):
                    p.x[:, 0, 18:21] = p.f.ball[:, 3:6]/6000.
                    p.f.ball[:, :2] += p.f.ball[:, 3:5]/15.
                    p.pay()
                for key, seat, amount in (('save', keeper, .30), ('forcedSave', player, .05),
                                          ('shot', player, .15)):
                    torch.testing.assert_close(part(p, key)[:, seat], torch.tensor([amount, 0., amount, 0.]))

    def test_reused_driver_forecast_matches_fresh_calculation_across_goal_reset(self):
        rng = torch.Generator().manual_seed(4162)
        for size in (1, 2, 3):
            p = Play(size, 4)
            f = p.f
            f.ball[:, :2] = torch.randn(4, 2, generator=rng)*1500.
            f.ball[:, 3:6] = torch.randn(4, 3, generator=rng)*1300.
            f.cars[..., :2] = torch.randn(4, f.c, 2, generator=rng)*1400.
            f.cars[..., 2] = 17.
            f.cars[..., 10] = f.cars[..., 14] = f.cars[..., 16] = 1.
            f.ball[0, 1] = 5300.
            new = SimpleNamespace(n=f.n, c=f.c, cars=f.cars.clone(), ball=f.ball.clone())
            new.ball[0].zero_()
            new.ball[0, 2] = 93.
            new.cars[0, :, 1] = 2000.
            delta = torch.zeros_like(f.scores)
            delta[0, 0] = 1.
            p.stop[0] = True
            p.reward.step(f, delta, f.scores, p.stop, p.stop, p.x, next_fields=new)
            args = new.cars, new.ball, torch.zeros(f.n, 34), torch.zeros(f.n, f.c, 8)
            torch.testing.assert_close(observe(*args, forecast=p.reward.attack.forecast), observe(*args),
                                       atol=1e-6, rtol=1e-6)

    def test_idle_credit_only_after_three_seconds_and_cleared_on_restart(self):
        p = Play(1, 1)
        c = p.f.cars
        c[..., 0], c[..., 1], c[..., 2], c[..., 16] = 0., -5400., 17., 1.
        c[0, :, 10] = torch.tensor([-1., 1.])
        c[..., 8] = .4  # Wall contact shakes the car without turning it.
        for _ in range(45):
            p.pay()
            self.assertFalse(part(p, 'netIdle').any())
        actual = p.pay()
        torch.testing.assert_close(part(p, 'netIdle'), torch.tensor([[-.001, 0.]]))
        torch.testing.assert_close(actual, p.reward.credits.sum(-1))
        for stopped in (True, False):
            p.stop.fill_(stopped)
            p.pay()
            self.assertFalse(part(p, 'netIdle').any())

    def test_passer_and_finisher_have_separate_credits_through_a_goal(self):
        for side in (0, 1):
            sign, passer, finisher = 1-2*side, side*2, side*2+1
            p = Play(2, 2)
            p.f.ball[:, 0] = sign*1230.
            p.f.ball[:, 1] = sign*2000.
            p.f.cars[:, passer, 0] = sign*1230.
            p.f.cars[:, passer, 1] = sign*1840.
            p.f.cars[:, finisher, 0] = sign*1230.
            p.f.cars[:, finisher, 1] = sign*2510.
            p.f.cars[:, passer:finisher+1, 4] = sign*1000.
            d = torch.tensor([1., 1., -1., -1.])

            def play(vx, vy, *cars, goal=False):
                b, c, x = p.f.ball, p.f.cars, p.x
                x[..., 0] = c[..., 0]*d/4100.
                x[..., 1] = c[..., 1]*d/5200.
                x[..., 4] = c[..., 4]*d/2300.
                x[..., 15] = (b[:, :1]-c[..., 0])*d/8200.
                x[..., 16] = (b[:, 1:2]-c[..., 1])*d/10400.
                x[..., 18] = b[:, 3:4]*d/6000.
                x[..., 19] = b[:, 4:5]*d/6000.
                b[:, 3], b[:, 4] = sign*vx, sign*vy
                b[:, :2] += b[:, 3:5]/15.
                delta = torch.zeros_like(p.f.scores)
                if goal:
                    p.stop.fill_(True)
                    delta[:, side] = 1.
                p.pay(*cars, delta=delta)

            play(0., 1200., passer)
            for _ in range(7):
                play(0., 1200.)
            play(-1230., 2600., finisher)
            paid = part(p, 'pass').clone()
            self.assertEqual(paid.count_nonzero(), 4)
            self.assertTrue((paid[:, passer] == .08).all())
            self.assertTrue((paid[:, finisher] == .04).all())
            play(-1230., 2600.)
            self.assertFalse(part(p, 'pass').any())
            # Identical flight except for a defender's intervening touch.
            p.f.touched[1, 2-passer] = 1.
            p.reward.step(p.f, p.f.scores, p.f.scores, p.stop, p.stop, p.x)
            for _ in range(12):
                play(-1230., 2600.)
                self.assertFalse(part(p, 'assist').any())
            play(-1230., 2600., goal=True)
            assist = part(p, 'assist')
            self.assertEqual(assist.count_nonzero(), 1)
            self.assertAlmostEqual(float(assist[0, passer]+paid[0, passer]), .40)
            self.assertTrue((part(p, 'team')[:, passer:finisher+1] == 6.).all())

    def test_each_side_first_shooter_only_never_coasting_or_repeated_credit(self):
        for size in (1, 2, 3):
            for team in (0, 1):
                s = 1-2*team
                car = size*team+size-1
                p = Play(size)
                next_ball(p, s*2200., s*1900., car)
                self.assertFalse(part(p, 'shot').any())
                total = torch.zeros_like(p.f.touched)
                for i in range(1, 9):
                    next_ball(p, s*(2200.+130.*i), s*1900.)
                    total += part(p, 'shot')
                self.assertEqual(total.count_nonzero(), 1)
                self.assertAlmostEqual(float(total[0, car]), .15)
                self.assertFalse(part(p, 'forcedSave').any())

    def test_no_graze_contest_passive_or_unconfirmed_shot(self):
        for touches in ((), (0, 1), (1, 2), (1,)):
            p = Play()
            p.f.ball[:, 4] = 1800.  # Already going in.
            next_ball(p, 2600., 2000., *touches)
            for y in (2750., 2900., 3050.):
                next_ball(p, y, 2000.)
                for key in OFFENSE:
                    self.assertFalse(part(p, key).any(), key)
        p = Play()
        next_ball(p, 3000., 1700., 0)
        p.f.ball[:, 3] = 2300.
        next_ball(p, 3110., 1500.)
        next_ball(p, 3210., 1500.)
        self.assertFalse(part(p, 'shot').any())
        self.assertFalse(p.reward.attack.shot.any())

    def test_immediate_goal_and_short_tap_in_reset_the_field(self):
        p = Play(1)
        next_ball(p, 5120., 300., 0)
        p.stop.fill_(True)
        p.pay(delta=torch.tensor([[1., 0.]]))
        self.assertAlmostEqual(float(part(p, 'shot')[0, 0]), .15)
        self.assertFalse(any(x.any() for x in p.reward.attack.buffers))
        p = Play(2)
        p.stop.fill_(True)
        p.f.ball[:, 1] = -5215.
        p.f.ball[:, 4] = -1200.
        p.pay(3, delta=torch.tensor([[0., 1.]]))
        self.assertAlmostEqual(float(part(p, 'shot')[0, 3]), .15)
        self.assertEqual(part(p, 'shot').count_nonzero(), 1)

    def test_forced_save_only_shooter_and_actual_saver_after_six_frames(self):
        for first in (True, False):
            p = Play(3)
            next_ball(p, 3000., 1800., 2)
            y = 3120.
            if first:
                next_ball(p, 3240., 1800.)
                y = 3360.
            total = part(p, 'shot').clone()
            p.f.cars[:, 4, 1] = y
            p.f.cars[:, 4, 0] = 125.
            p.f.cars[:, 4, 4] = 0.
            next_ball(p, y, 0., 4)
            for i in range(5):
                self.assertFalse(part(p, 'forcedSave').any())
                next_ball(p, y, 0.)
            self.assertTrue(p.reward.held[0, 1])
            self.assertAlmostEqual(float(part(p, 'save')[0, 4]), .30)
            self.assertAlmostEqual(float(part(p, 'forcedSave')[0, 2]), .05)
            total += part(p, 'shot')+part(p, 'forcedSave')
            self.assertAlmostEqual(float(total.sum()), .20)
            self.assertEqual(total.count_nonzero(), 1)
            next_ball(p, y, 0.)
            self.assertFalse(part(p, 'forcedSave').any())

    def test_save_followed_by_immediate_rebound_is_not_confirmed(self):
        p = Play(2)
        next_ball(p, 3500., 1900., 1)
        next_ball(p, 3600., -1200., 2)
        for pos in (3520., 3440., 3360.):
            next_ball(p, pos, -1200.)
        next_ball(p, 3340., 2500., 0)
        self.assertAlmostEqual(float(part(p, 'rebound')[0, 0]), .06)
        next_ball(p, 3500., 2500.)
        self.assertFalse(part(p, 'rebound').any() or part(p, 'forcedSave').any())
        self.assertFalse(part(p, 'save').any())

    def test_backboard_needs_an_attacking_attempt_and_new_recovery(self):
        p = Play(2, 3)
        p.f.ball[:, 0] = 1130.
        p.f.ball[:, 1] = 4600.
        p.f.ball[:, 4] = 1550.
        p.f.touched[:2, 0] = 1.
        p.reward.step(p.f, p.f.scores, p.f.scores, p.stop, p.stop, p.x)
        next_ball(p, 4990., -1000.)
        next_ball(p, 4820., -1000.)
        p.x[:, 0, 19] = -1000./6000.
        p.f.ball[:, 4] = 900.
        p.f.touched[:, 1] = 1.
        p.f.touched[1, 3] = 1.
        p.reward.step(p.f, p.f.scores, p.f.scores, p.stop, p.stop, p.x)
        self.assertEqual(part(p, 'rebound').count_nonzero(), 1)
        self.assertAlmostEqual(float(part(p, 'rebound')[0, 1]), .06)
        next_ball(p, 4930., 1200., 1)
        self.assertFalse(part(p, 'rebound').any())

    def test_pressure_requires_real_progress_and_is_bounded(self):
        p = Play(3)
        p.f.ball[:, 0] = 1600.
        p.f.cars[:, 2, 0] = 1710.
        p.f.cars[:, 2, 4] = 420.
        total = torch.zeros_like(p.f.touched)
        for i in range(90):
            y = 1100.+28.*i
            p.f.cars[:, 2, 1] = y
            next_ball(p, y, 420., *([2] if i == 0 else []))
            total += part(p, 'pressure')
            if i < 3 or i >= 80:
                self.assertFalse(part(p, 'pressure').any())
            if i == 5:
                next_ball(p, y, 420.)
                self.assertFalse(part(p, 'pressure').any())
        self.assertEqual(total.count_nonzero(), 1)
        self.assertAlmostEqual(float(total[0, 2]), .03, places=6)
        self.assertAlmostEqual(float(p.reward.paid[0, 0]), .12, places=6)

    def test_opportunity_checks_receiver_interception_and_observed_travel(self):
        p = Play(2, 5)
        p.f.ball[:, 0] = 1350.
        p.f.cars[..., 2] = 17.
        p.f.cars[:, 1, 0] = 1350.
        p.f.cars[:, 1, 1] = 2950.
        p.f.cars[:, 2, 0] = torch.tensor([-3600., 1350., -3600., 1350., -3600.])
        p.f.cars[:, 2, 1] = 2950.
        p.f.cars[2, 1, 18] = 1.
        p.f.cars[3, 2, 18] = 1.
        next_ball(p, 2000., 1700., 0)
        self.assertFalse(part(p, 'chance').any())
        next_ball(p, 2113., 1700.)
        self.assertFalse(part(p, 'chance').any())
        p.f.touched[4, 2] = 1.
        p.f.ball[:, 1] = 2226.
        p.reward.step(p.f, p.f.scores, p.f.scores, p.stop, p.stop, p.x)
        chance = part(p, 'chance').clone()
        self.assertTrue((chance[0, 0] > chance[1, 0]) & (chance[0, 0] > chance[2, 0]))
        self.assertEqual(chance[0, 0], chance[3, 0])
        self.assertEqual(float(chance[4, 0]), 0.)
        self.assertFalse(chance[:, 1:].any())
        self.assertTrue((chance <= .15).all())
        p.x[:, 0, 18:21] = p.f.ball[:, 3:6]/6000.
        p.f.ball[:, 3] = -1250.
        p.f.ball[:, 1] = 2330.
        p.f.ball[:, 4] = 2500.
        p.pay(0)
        p.f.ball[:, 0] = 1215.
        next_ball(p, 2600., 2500.)
        self.assertGreater(float(part(p, 'shot')[0, 0]), 0.)
        self.assertAlmostEqual(float(chance[0, 0]+part(p, 'shot')[0, 0]), .15)
