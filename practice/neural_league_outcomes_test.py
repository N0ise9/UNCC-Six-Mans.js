"""Check the actual per-seat league returns, including delayed reversals."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_actor import GAMMA
from gpu_league import Reward
from match_priorities import CONCEDE, GOAL, OPPONENT, RESULT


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
        torch.testing.assert_close(entry[:, 0], .02*torch.tensor([1., .5, 0., .5**.5]))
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
        torch.testing.assert_close(p.reward.preparation[:, 0], .02*p.x[:, 0, 10].sqrt())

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
        self.assertTrue((total[:, 2] <= .09).all())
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

    def test_only_opponent_control_costs_points_once_until_a_real_steal(self):
        for size in (1, 2, 3):
            p = Play(size)
            for car, charged in ((0, True), (0, False), (size, True), (0, True)):
                p.f.cars[..., 0] = 3000.
                self.assertFalse(p.pay().any())
                p.f.cars[:, car, 0] = 120.
                self.assertFalse(p.pay(car).any())
                self.assertFalse(p.pay().any())
                expected = torch.zeros(1, 2)
                if charged:
                    expected[:, 1-car//size] = -OPPONENT
                torch.testing.assert_close(p.pay(), expected.repeat_interleave(size, -1))
                self.assertFalse(p.pay(car).any())
            p.stop.fill_(True)
            self.assertFalse(p.pay(0).any())
            self.assertFalse(p.reward.control.any() or p.reward.owner.any())

    def test_shot_then_save_or_goal_leaves_only_the_discounted_outcome(self):
        for size in (1, 2, 3):
            p = Play(size, n=2)
            p.f.ball[:, 1] = torch.tensor([3300., -3300.])
            p.f.ball[:, 4] = torch.tensor([1700., -1700.])
            first = p.pay()
            self.assertTrue((first[0, :size] > 0.).all())
            torch.testing.assert_close(first[0], first[1].flip(-1))
            total = first + GAMMA*p.pay()
            p.f.ball[0, 4] = 0.  # Blue shot saved. Orange scores in the other field.
            p.stop[1] = True
            last = p.pay(delta=torch.tensor([[0., 0.], [0., 1.]]),
                         winner=torch.tensor([[0., 0.], [-1., 1.]]))
            self.assertTrue((last[0, size:] > 0.).all())
            total += GAMMA**2*last
            expected = torch.tensor([[0., 0.], [-CONCEDE-RESULT, GOAL+RESULT]])
            torch.testing.assert_close(total, GAMMA**2*expected.repeat_interleave(size, -1))
            self.assertFalse(p.reward.danger.any())

    def test_repeated_shot_paths_cannot_be_farmed(self):
        p = Play()
        p.f.ball[:, 1] = 3300.
        total = 0.
        for i in range(32):
            p.f.ball[:, 4] = 0. if i%2 else 1700.
            total += GAMMA**i*p.pay()
        torch.testing.assert_close(total, torch.zeros_like(total))
