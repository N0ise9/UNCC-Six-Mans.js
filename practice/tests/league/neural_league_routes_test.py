"""Real control matching, clean windows and detached GPU route trials."""
from math import pi
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_fields import Fields, LIBRARY
from gpu_observations import observe
from league_routes import RoutePractice, _starts, _opportunities, _bearing, TICKS
from match_policy import BASE_WIDTH


def examples(device="cpu", n=16):
    cars = torch.zeros(n, 2, 19, device=device)
    ball = torch.zeros(n, 9, device=device)
    cars[:, 0, 1], cars[:, 1, 1] = -1800., 3800.
    cars[..., 2] = 17.
    cars[:, 0, 10], cars[:, 1, 10] = 1., -1.
    cars[..., 14:18] = cars.new_tensor([1., 33., 1., 1.])
    angles = torch.linspace(-150, 150, n, device=device)*pi/180
    ball[:, 0] = angles.sin()*1600.
    ball[:, 1] = angles.cos()*1600.-1800.
    ball[:, 2] = 93.
    x = observe(cars, ball, ball.new_zeros(n, 34), cars.new_zeros(n, 2, 8))[:, 0]
    y = x.new_zeros(TICKS, n, 8)
    y[..., 0] = 1.
    yes = torch.ones(TICKS, n, dtype=torch.bool, device=device)
    return SimpleNamespace(x=x.repeat(TICKS, 1, 1), executed=y, mid_executed=y.clone(),
                           policy=yes.clone(), learner=yes.clone(), mid_active=yes.clone(),
                           touched=~yes, contested=~yes, terminal=~yes)


class Opportunities(TestCase):
    def test_full_basis_and_spin_survive_pack(self):
        b = examples()
        x = b.x[0]
        x[:, BASE_WIDTH+15:BASE_WIDTH+18] = x.new_tensor([.25, .5, 1.])
        x[:, BASE_WIDTH+31:BASE_WIDTH+34] = x.new_tensor([.5, .25, 0.])
        row = _starts(x)
        self.assertEqual(row.shape, (16, 47))
        torch.testing.assert_close(row[0, 6:9], torch.tensor([1.5, 3., 6.]))
        torch.testing.assert_close(row[0, 15:18], torch.tensor([3., 1.5, 0.]))
        torch.testing.assert_close(row[0, 18:28], torch.tensor([0., 1., 0., -1., 0., 0., 0., 0., 1., 33.]))
        target = _bearing(row[:, 9:], row[:, :9], 0.)
        torch.testing.assert_close(target, -target.flip(0))
        self.assertTrue((target*x[:, 15] < 0.).all())

    def test_excludes_rivals_moves_kickoffs_man_down_and_obstructed_approaches(self):
        b = examples()
        b.learner[0, 0] = b.policy[0, 1] = b.mid_active[0, 2] = False
        b.x[0, 3, 13] = b.x[0, 4, 27] = b.x[0, 5, BASE_WIDTH+36] = 1.
        b.contested[4, 6] = b.touched[2, 7] = b.terminal[3, 8] = True
        b.mid_executed[5, 9, 5] = 1.
        b.x[0, 10, 26] = .5
        b.x[0, 11, 11] = 0.
        b.x[0, 12, 25] = -.75
        b.x[0, 13, 32], b.x[0, 13, 44] = 1., .1
        b.terminal[25, 14] = True
        priority, before = _opportunities(b, 1)
        self.assertTrue((priority[0, :14] < 0.).all())
        self.assertEqual(int(before[0, 14]), 25)
        self.assertTrue((priority[0, 14:] > 0.).all())
        b.learner.fill_(False)
        practice = RoutePractice(SimpleNamespace(c=2))
        self.assertEqual([len(t) for t in practice.lessons(b)], [0, 0])
        self.assertEqual(practice.attempts, 0)

    def test_team_touch_closes_the_entire_approach(self):
        b = examples()
        b.touched[6, 0] = True
        b.touched[55, 2] = True
        priority, until = _opportunities(b, 2)
        self.assertEqual(until[0, :2].tolist(), [6, 6])
        self.assertGreater(int(until[0, 2]), 6)
        self.assertTrue((priority[0, :4] < 0.).all())


@skipUnless(LIBRARY.is_file() and torch.cuda.is_available(), "Local RocketGPU required")
class Probes(TestCase):
    def test_real_hits_and_reuse_preserve_live_arenas_and_do_not_teach_coasting(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), Fields(4, 1, 71) as fields:
            initial = fields._buffer.clone()
            b = examples(fields.device, 128)
            practice = RoutePractice(fields)
            x, y = practice.lessons(b)
            self.assertGreater(len(y), 30)
            self.assertEqual(practice.accepted, len(y))
            self.assertTrue((x[:, 15]*y < 0.).all())
            torch.testing.assert_close(x, practice.lessons(b)[0])
            b.executed[..., 6] = 1.
            b.mid_executed[..., 6] = 1.
            b.x[..., BASE_WIDTH+34] = 0.
            self.assertEqual(len(practice.lessons(b)[1]), 0)
            b.mid_executed.zero_()
            b.executed.zero_()
            self.assertEqual(len(practice.lessons(b)[1]), 0)
            torch.testing.assert_close(initial, fields._buffer)
