"""Spin-sensitive goal, clearance and save attribution for both teams."""
from unittest import TestCase

import torch

from gpu_observations import observe
from match_guard import _predictor
from tests.gpu.neural_gpu_floor_forecast_test import reference
from tests.league.neural_league_outcomes_test import Play
from tests.league.neural_league_rewards_test import part


def observe_play(p):
    f = p.f
    p.x = observe(f.cars, f.ball, torch.zeros(f.n, 34), torch.zeros(f.n, f.c, 8),
                  kickoff=torch.zeros(f.n, dtype=torch.bool))


class RollingCredit(TestCase):
    def test_first_handover_clearance_needs_an_actual_incoming_shot(self):
        # Identical position and velocity, opposite spin. One ball reverses
        # before reaching the goal. Only the other interception is a save.
        p = Play(3, 4)
        f = p.f
        fields = torch.arange(4)
        defenders = torch.tensor([1, 1, 4, 4])
        side = torch.tensor([1., 1., -1., -1.])
        f.ball[:, 1], f.ball[:, 2], f.ball[:, 4] = -4830.*side, 93.15, -150.*side
        f.ball[:, 6] = torch.tensor([-6., 5., 6., -5.])
        f.cars[fields, defenders, 0] = 0.
        f.cars[fields, defenders, 1] = -4960.*side
        for i, row in enumerate(f.ball):
            path = reference(row.tolist())
            self.assertEqual(bool((-side[i]*path[:, 1] >= 5213.).any()), i%2 == 1)
        observe_play(p)
        torch.testing.assert_close(p.x[fields, defenders, 27], torch.tensor([0., 1., 0., 1.]))
        f.ball[:, 4], f.ball[:, 6] = 400.*side, 0.
        f.touched[fields, defenders] = 1.
        p.reward.step(f, f.scores, f.scores, p.stop, p.stop, p.x)
        for _ in range(5):
            self.assertFalse(part(p, "save").any())
            observe_play(p)
            f.ball[:, 1] += f.ball[:, 4]/15.
            p.pay()
        expected = torch.zeros_like(f.touched)
        expected[1, 1] = expected[3, 4] = .30
        torch.testing.assert_close(part(p, "save"), expected)

    def test_side_spin_deflection_into_own_net_is_never_a_good_touch(self):
        # A straight-line projection misses the near post both before and
        # after this touch. The actual deflection curls inside the post.
        p = Play(2, 2)
        f = p.f
        fields, defenders = torch.arange(2), torch.tensor([1, 3])
        side = torch.tensor([1., -1.])
        f.ball[:, 0], f.ball[:, 1], f.ball[:, 2] = 850.*side, -4540.*side, 93.15
        f.ball[:, 4] = -900.*side
        f.cars[fields, defenders, 0] = 850.*side
        f.cars[fields, defenders, 1] = -4680.*side
        self.assertFalse(any((reference(row.tolist())[:, 1].abs() >= 5213.).any() for row in f.ball))
        observe_play(p)
        self.assertFalse(p.x[fields, defenders, 27].any())
        f.ball[:, 1], f.ball[:, 4], f.ball[:, 7] = -4580.*side, -390.*side, -6.*side
        f.touched[fields, defenders] = 1.
        p.reward.step(f, f.scores, f.scores, p.stop, p.stop, p.x, next_fields=f)
        self.assertFalse((p.reward.credits[fields, defenders] > 0.).any())
        self.assertTrue((p.reward.fault[fields, defenders] > 0).all())
        # Run the entire flight at the driver's 15 Hz. A defender only pays
        # on the actual goal. A subsequent reset must not charge twice.
        self.assertFalse(part(p, "ownGoal").any())
        rs, predictor = _predictor()
        start = rs.BallState(pos=rs.Vec(850., -4580., 93.15), vel=rs.Vec(0., -390., 0.),
                             ang_vel=rs.Vec(0., -6., 0.))
        path = predictor.get_ball_prediction(start, 1000, 46, 8)
        mirror = torch.tensor([-1., -1., 1.]*3)
        for step in path[1:]:
            observe_play(p)
            f.ball[0] = torch.tensor([*step.pos.as_tuple(), *step.vel.as_tuple(), *step.ang_vel.as_tuple()])
            f.ball[1] = f.ball[0]*mirror
            if step.pos.y <= -5213.:
                p.stop.fill_(True)
                p.pay(delta=torch.tensor([[0., 1.], [1., 0.]]))
                break
            f.touched.zero_()
            p.reward.step(f, f.scores, f.scores, p.stop, p.stop, p.x, next_fields=f)
            self.assertFalse(part(p, "ownGoal").any())
        else:
            self.fail("The simulated deflection missed the goal")
        expected = torch.zeros_like(f.touched)
        expected[fields, defenders] = -.60
        torch.testing.assert_close(part(p, "ownGoal"), expected)
        p.pay()
        self.assertFalse(part(p, "ownGoal").any())
