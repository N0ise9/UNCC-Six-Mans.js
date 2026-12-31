"""Check the actual per-seat league returns, including delayed reversals."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_league import Reward
from league_rewards import CONCEDE, GOAL, RESULT


class Play:
    def __init__(self, size=2, n=1):
        c = 2*size
        self.f = f = SimpleNamespace(n=n, c=c, cars=torch.zeros(n, c, 19),
                                     touched=torch.zeros(n, c), scores=torch.zeros(n, 2),
                                     ball=torch.zeros(n, 9))
        f.ball[:, 2] = 93.
        f.cars[..., 0] = 3000.
        self.x = torch.zeros(n, c, 28)
        self.x[..., 11] = self.x[..., 21] = 1.
        self.reward = Reward(f)
        self.stop = torch.zeros(n, dtype=torch.bool)

    def pay(self, *seats, delta=None, winner=None):
        f = self.f
        f.touched.zero_()
        f.touched[:, list(seats)] = 1.
        return self.reward.step(f, f.scores if delta is None else delta,
                                f.scores if winner is None else winner, self.stop, self.stop, self.x)


class Outcomes(TestCase):
    def test_reserve_is_pre_action_once_per_play_even_if_boost_changes(self):
        p = Play(n=4)
        p.x[:, 0, 10] = torch.tensor([1., .25, 0., .5])
        p.x[:, 0, 21] = 1/3
        self.assertFalse(p.pay().any())
        p.x[:, 0, 10] = torch.tensor([0., .9, 1., .5])
        p.f.ball[:, 4] = 2400.
        p.pay(0)
        entry = p.reward.preparation
        torch.testing.assert_close(entry[:, 0], .01*torch.tensor([1., .5, 0., .5**.5]))
        self.assertFalse(entry[:, 1:].any())
        p.pay(0)
        self.assertFalse((p.reward.preparation+p.reward.impact).any())
        p.x[:, 0, 21] = 1.
        for _ in range(14):
            p.pay()
        p.pay(0)
        self.assertFalse((p.reward.preparation+p.reward.impact).any())
        for _ in range(15):
            p.pay()
        p.pay(0)
        torch.testing.assert_close(p.reward.preparation[:, 0], .01*p.x[:, 0, 10].sqrt())

    def test_miss_shared_hit_own_shot_and_kickoff_do_not_pay_contact_bonuses(self):
        for seats in ((), (0, 2), (0, 1), (0,)):
            p = Play()
            p.x[..., 10] = 1.
            p.f.ball[:, 1] = -3300.
            p.f.ball[:, 4] = -1750.
            p.pay(*seats)
            self.assertFalse((p.reward.impact+p.reward.preparation+p.reward.speed).any())
        p = Play()
        p.x[..., 13] = 1.
        p.f.ball[:, 4] = 2500.
        p.pay(0)
        self.assertFalse((p.reward.impact+p.reward.preparation+p.reward.speed).any())
        self.assertFalse(p.reward.plays.remaining.any())

    def test_impact_scales_with_direction_airtime_height_and_only_pays_improvement(self):
        p = Play(size=3, n=4)
        p.x[:, 2, 21] = .1
        p.x[:, 2, 2] = torch.tensor([17., 180., 1000., 1000.])/2050.
        p.x[1:3, 2, 11] = 0.
        for _ in range(15):
            self.assertFalse(p.pay().any())
        p.x[3, 2, 11] = 0.
        p.f.ball[:, 4] = 500.
        p.pay(2)
        first = p.reward.impact
        p.f.ball[:, 4] = 1700.
        p.pay(2)
        total = first+p.reward.impact
        self.assertTrue((total[:, 2] > first[:, 2]).all())
        self.assertTrue(total[2, 2] > total[3, 2] > total[0, 2])
        self.assertTrue(total[2, 2] > total[1, 2] > total[0, 2])
        self.assertTrue((total[:, 2] <= .045).all())
        self.assertEqual(total.count_nonzero().item(), 4)
        p.x[:, 0, 19] = 1700./6000.
        self.assertFalse(p.pay(2).any())
        p.x[:, 0, 19] = 0.
        p.f.ball[:, 4] = -1700.
        p.pay(5)
        self.assertEqual(p.reward.impact[:, 5].count_nonzero().item(), 4)
        torch.testing.assert_close(p.reward.impact[:, 5], total[0, 2].expand(4))

    def test_demo_or_reset_clears_entry_without_spending_it(self):
        p = Play(n=2)
        p.x[:, 0, 10] = p.x[:, 0, 21] = .25
        p.pay()
        p.f.cars[0, 0, 18] = 1.
        p.stop[1] = True
        self.assertFalse(p.pay().any())
        self.assertFalse(p.reward.plays.remaining.any() or p.reward.plays.reserve.any())

    def test_no_points_for_proximity_territory_speed_or_number_of_cars(self):
        for size in (1, 2, 3):
            p = Play(size)
            p.f.cars[:, :size, 0] = 255.
            for y in (0., 0., 0., 0., 500., 2200., 4500., -4000.):
                p.f.ball[:, 1] = p.f.cars[:, :size, 1] = y
                self.assertFalse(p.pay().any())
                self.assertFalse(p.reward.held.any())
            p.f.cars[..., 3] = 1800.
            for _ in range(5):
                self.assertFalse(p.pay(0).any())

    def test_another_car_cannot_finish_a_possession_by_driving_nearby(self):
        p = Play()
        p.f.cars[:, :2, 0] = 120.
        self.assertFalse(p.pay(0).any())
        p.f.cars[:, 0, 0] = 1700.
        for _ in range(5):
            self.assertFalse(p.pay().any())
            self.assertFalse(p.reward.held.any())
        self.assertFalse(p.pay(1, 3).any())
        for _ in range(4):
            self.assertFalse(p.pay().any())
        self.assertFalse(p.reward.held.any())

    def test_stationary_control_changes_owner_without_farming_turnover_costs(self):
        for size in (1, 2, 3):
            p = Play(size)
            for car in (0, 0, size, 0):
                p.f.cars[..., 0] = 3000.
                # Separate possessions beyond the three-decision 50/50 window.
                for _ in range(3):
                    self.assertFalse(p.pay().any())
                p.f.cars[:, car, 0] = 120.
                self.assertFalse(p.pay(car).any())
                self.assertFalse(p.pay().any())
                self.assertFalse(p.pay().any())
                self.assertTrue(p.reward.owner[0, car//size])
                self.assertFalse(p.reward.owner[0, 1-car//size])
                p.pay(car)
                # A new touch without useful progress has no team cost either.
                self.assertFalse(p.reward.credits[..., 0].any())
            p.stop.fill_(True)
            self.assertFalse(p.pay(0).any())
            self.assertFalse(p.reward.control.any() or p.reward.owner.any())

    def test_passive_incoming_shot_never_pays_or_reduces_concession(self):
        for size in (1, 2, 3):
            p = Play(size, n=2)
            # Keep all cars goal-side so this checks only the shot and goal.
            p.f.cars[:, :size, 1] = -3900.
            p.f.cars[:, size:, 1] = 3900.
            p.f.ball[:, 1] = torch.tensor([3300., -3300.])
            p.f.ball[:, 4] = torch.tensor([1700., -1700.])
            for _ in range(6):
                self.assertFalse(p.pay().any())
                self.assertTrue(p.reward.threat[0, 0] and p.reward.threat[1, 1])
            p.f.ball[0, 4] = 0.  # First shot misses. Orange scores in the other field.
            p.stop[1] = True
            last = p.pay(delta=torch.tensor([[0., 0.], [0., 1.]]),
                         winner=torch.tensor([[0., 0.], [-1., 1.]]))
            expected = torch.tensor([[0., 0.], [-CONCEDE-RESULT, GOAL+RESULT]])
            torch.testing.assert_close(last, expected.repeat_interleave(size, -1))
            p.stop.fill_(True)
            self.assertFalse(p.pay().any())

    def test_slow_goal_line_roller_cannot_pay_a_save_or_count_as_control(self):
        p = Play()
        p.f.ball[:, 1] = -4900.
        p.x[:, 0, 19] = -460./6000.
        p.f.ball[:, 4] = -449.
        p.f.cars[:, 0, :3] = torch.tensor([110., -4900., 17.])
        p.f.cars[:, 0, 4] = -449.
        for _ in range(3):
            self.assertFalse(p.pay(0).any())
            self.assertTrue(p.reward.threat[0, 1])
            self.assertFalse(p.reward.held.any())

    def test_another_teammates_touch_restarts_the_control_check(self):
        p = Play()
        p.f.cars[:, :2, 0] = torch.tensor([110., -110.])
        self.assertFalse(p.pay(0).any())
        self.assertFalse(p.pay().any())
        self.assertFalse(p.pay(1).any())
        self.assertFalse(p.reward.held.any())
        self.assertFalse(p.pay().any())
        self.assertFalse(p.pay().any())
        self.assertTrue(p.reward.held[0, 0])
        self.assertEqual(p.reward.control.tolist(), [[0, 3, 0, 0]])

    def test_forecast_horizon_and_incidental_contact_do_not_earn_shot_or_burn_reserve(self):
        p = Play()
        p.x[:, 0, 10] = 1.
        p.x[:, 0, 19] = 1000./6000.
        p.f.ball[:, 1] = 2560.
        p.f.ball[:, 4] = 1000.
        self.assertFalse(p.pay().any())
        p.f.ball[:, 1] = 2626.
        p.f.ball[:, 4] = 1005.
        self.assertFalse(p.pay(0).any())
        self.assertTrue(p.reward.threat[0, 0])
        p.x[:, 0, 10] = 0.
        p.f.ball[:, 4] = 3500.
        p.pay(0)
        self.assertGreater(p.reward.preparation[0, 0], 0.)

    def test_incoming_trace_then_goal_no_passive_refund(self):
        # Brain trace #14253. The old danger term added .00256 every
        # decision and gave back .32 on the goal itself.
        p = Play(size=1)
        for row in ([1031, -4596, 130, -2350, -2027, -93],
                    [719, -4866, 112, -2341, -2018, -179]):
            p.f.ball[0, :6] = torch.tensor(row)
            self.assertEqual(p.pay()[0, 0], 0.)
            self.assertTrue(p.reward.threat[0, 1])
        p.stop.fill_(True)
        torch.testing.assert_close(p.pay(delta=torch.tensor([[0., 1.]])),
                                   torch.tensor([[-CONCEDE, GOAL]]))

    def test_shot_save_and_deflection_credit_only_the_car_that_removed_danger(self):
        p = Play(size=3)
        p.f.ball[0, 1] = -3300.
        p.f.ball[0, 4] = -2000.
        shot = p.pay(4)
        self.assertTrue(shot[0, 4] > 0)
        self.assertEqual(shot.count_nonzero(), 1)
        p.x[..., 10] = 1.
        p.x[:, 0, 19] = -2000./6000.
        p.f.ball[0, 4] = -1500.
        self.assertFalse(p.pay(1).any())   # Slower but still going in.
        self.assertTrue(p.reward.threat[0, 1])
        p.x[:, 0, 19] = -1500./6000.
        p.f.ball[0, 3] = 2000.            # Teammate directs it wide.
        save = p.pay(2)
        self.assertTrue(save[0, 2] > 0.)
        self.assertEqual(save.count_nonzero(), 1)
        self.assertFalse(p.pay().any())
