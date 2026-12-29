"""Check attribution, timing and the two team perspectives."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_match import HZ
from league_rotation import Rotation


class Play:
    """Same play in two fields, blue attacking in one and orange in the other."""

    def __init__(self, size=2):
        self.size = size
        self.f = SimpleNamespace(c=2*size, ball=torch.zeros(2, 9),
                                 cars=torch.zeros(2, 2*size, 19),
                                 touched=torch.zeros(2, 2*size))
        self.x = torch.zeros(2, 2*size, 28)
        self.active = torch.zeros(2, 2*size, dtype=torch.bool)
        self.rotation = Rotation(self.f)
        self.ball()
        for i in range(size):
            self.car(i, 0., -1800.*i, eta=.3+i, rank=i)

    def ball(self, y=1700., vy=0.):
        self.target = y
        self.f.ball[:, 1] = torch.tensor([y, -y])
        self.f.ball[:, 4] = torch.tensor([vy, -vy])

    def car(self, seat, x, y, rank=0, eta=.3, opponent=1., vy=0., z=17.,
            boost=25., active=True, danger=False, target_x=0.):
        for field, side in enumerate((1., -1.)):
            i = field*self.size+seat
            self.active[field, i] = active
            self.f.cars[field, i, :3] = torch.tensor([x*side, y*side, z])
            state = self.x[field, i]
            state[1] = y/5200.
            state[4] = vy/2300.
            state[10] = boost/100.
            state[15:18] = torch.tensor([-x/8200., (self.target-y)/10400., (93.-z)/2050.])
            state[21:28] = torch.tensor([eta/3., target_x/4100., self.target/5200., 93./2050.,
                                         (opponent-eta)/4., rank/2., float(danger)])

    def run(self, *hits, count=1):
        self.f.touched.zero_()
        for seat in hits:
            self.f.touched[0, seat] = self.f.touched[1, seat+self.size] = 1.
        for _ in range(count):
            values = self.rotation.step(self.x, self.f, self.active)
        result = torch.stack(values)
        torch.testing.assert_close(result[:, 0, :self.size], result[:, 1, self.size:])
        assert not result[:, 0, self.size:].any() and not result[:, 1, :self.size].any()
        return result[:, 0, :self.size]


class RotationTests(TestCase):
    def test_wrong_side_grows_then_saturates_and_the_back_quarter_is_exempt(self):
        for size in (1, 2, 3):
            p = Play(size)
            p.car(0, 0., 2300.)
            self.assertFalse(p.run(count=6).any())
            early = p.run()[0, 0]
            late = p.run(count=3*HZ)[0, 0]
            self.assertTrue(0 > early > late)
            self.assertAlmostEqual(float(late)*HZ, -.0075)
            self.assertEqual(late, p.run()[0, 0])
            p.ball(-3950.)
            p.car(0, 0., -2560.)
            self.assertEqual(p.run(count=10)[0, 0], 0.)
            p.car(0, 0., -2400.)
            self.assertLess(p.run(count=7)[0, 0], 0.)
            p.rotation.reset()
            self.assertEqual(p.run()[0, 0], 0.)

    def test_single_car_miss_cannot_earn_support_or_cut_credit(self):
        p = Play(1)
        p.car(0, 0., 1400., vy=900.)
        p.run(0)
        p.car(0, 0., 2100., 1, eta=2., opponent=.1, boost=0.)
        self.assertFalse(p.run(count=HZ)[1:].any())

    def test_only_sustained_cut_overlapping_a_better_commitment_gets_penalized(self):
        for size in (2, 3):
            p = Play(size)
            p.car(0, 0., 1300., vy=900.)
            p.car(1, 0., 1050., 1, eta=.55, vy=1100.)
            self.assertFalse(p.run().any())
            cost = p.run()[1]
            self.assertAlmostEqual(float(cost[1]), -.024)
            self.assertEqual(cost.count_nonzero(), 1)
            self.assertFalse(p.run(count=HZ)[1].any())
            for change in [dict(vy=-1100.), dict(eta=.2), dict(danger=True),
                           dict(active=False), dict(target_x=1400.)]:
                p.rotation.reset()
                p.car(1, 0., 1050., 1, **dict(dict(eta=.55, vy=1100.), **change))
                self.assertFalse(p.run(count=2)[1].any())
            p.rotation.reset()
            p.car(0, 0., 1300., vy=-900.)
            p.car(1, 0., 1050., 1, eta=.55, vy=1100.)
            self.assertFalse(p.run(count=2)[1].any())

    def test_crowding_only_costs_support_in_attack_and_allows_crossing(self):
        p = Play(3)
        p.car(0, 0., 1300.)
        p.car(1, 250., 1300., 1)
        p.car(2, 0., 1300., 2, z=1000.)
        self.assertFalse(p.run(count=5).any())
        cost = p.run()[2]
        self.assertAlmostEqual(float(cost[1])*HZ, -.006)
        self.assertEqual(cost.count_nonzero(), 1)
        p.car(0, 0., 1300., active=False)
        self.assertFalse(p.run()[2].any())
        p.car(0, 0., -1300.)
        p.car(1, 250., -1300., 1)
        self.assertFalse(p.run(count=HZ)[2].any())

    def test_spacing_needs_live_reachable_support_and_a_real_teammate_advance(self):
        p = Play(3)
        p.ball(vy=1000.)
        p.car(0, 0., 1460., vy=500.)
        p.car(1, 900., 50., 1, eta=1.4)
        p.car(2, -750., -1400., 2, eta=2.4)
        self.assertFalse(p.run(count=2*HZ).any())
        paid = p.run(0)[2]
        torch.testing.assert_close(paid, torch.tensor([0., .006, .006]))
        self.assertFalse(p.run(0).any())
        p.run(count=HZ)
        self.assertFalse(p.run(0, 1).any())
        p.ball(vy=-1100.)
        p.run(count=HZ)
        self.assertFalse(p.run(0).any())
        p.ball(vy=1100.)
        p.car(1, 900., 50., 1, eta=3.)
        p.car(2, -750., -3300., 2, eta=2.4)
        p.run(count=HZ)
        self.assertFalse(p.run(0).any())

    def test_rotation_requires_previous_involvement_a_lost_race_and_a_real_return(self):
        for case in ["paid", "fuel", "can_block", "no_help", "no_play", "danger",
                     "winning", "inactive", "restart", "stationary"]:
            with self.subTest(case=case):
                p = Play()
                p.car(0, 0., 1550.)
                if case != "no_play":
                    p.run(0)
                p.car(1, 0., 1250., eta=.5, active=case != "no_help")
                p.car(0, 0., 1000. if case == "can_block" else 2300., 1, eta=1.7,
                      opponent=2. if case == "winning" else .65, danger=case == "danger",
                      boost=20. if case == "fuel" else 0.)
                self.assertFalse(p.run()[1].any())
                if case == "inactive":
                    p.active.zero_()
                    p.run()
                if case == "restart":
                    p.rotation.reset()
                p.car(0, 0., 2300. if case == "stationary" else 50., 1, eta=1.45, vy=-900.)
                reward = p.run()[1]
                self.assertAlmostEqual(float(reward[0]), .015 if case == "paid" else 0.)
                self.assertEqual(float(reward[1]), 0.)
                self.assertFalse(p.run()[1].any())
