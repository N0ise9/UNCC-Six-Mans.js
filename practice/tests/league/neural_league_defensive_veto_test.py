"""Predicted own-net paths must not earn incidental rewards."""
from unittest import TestCase

import torch

from gpu_observations import observe
from tests.league.neural_league_outcomes_test import Play
from tests.league.neural_league_rewards_test import part


def capture(p):
    f = p.f
    p.x = observe(f.cars, f.ball, torch.zeros(f.n, 34), torch.zeros(f.n, f.c, 8),
                  kickoff=torch.zeros_like(p.stop))


def advance(p, *, regulation):
    f = p.f
    return p.reward.step(f, f.scores, f.scores, p.stop, p.stop, p.x,
                         next_fields=f if regulation else None)


class DefensiveVeto(TestCase):
    def test_sidewall_deflection_masks_contact_and_reserve_on_both_teams(self):
        for size in (1, 2, 3):
            p = Play(size, 2)
            f = p.f
            fields, defender = torch.arange(2), torch.tensor([0, size])
            side = torch.tensor([1., -1.])
            f.ball[:, 0], f.ball[:, 1], f.ball[:, 2] = 3780.*side, -1090.*side, 200.
            f.ball[:, 4] = -1640.*side
            f.cars[fields, defender, 0] = 3690.*side
            f.cars[fields, defender, 1] = -1050.*side
            f.cars[fields, defender, 15] = 80.
            capture(p)
            self.assertFalse(p.x[fields, defender, 27].any())
            f.ball[:, 0], f.ball[:, 1] = 3880.*side, -1200.*side
            f.ball[:, 3], f.ball[:, 5] = 2630.*side, 100.
            f.touched[fields, defender] = 1.
            advance(p, regulation=True)
            # The straight lane misses. The wall rebound crosses at 2.57s,
            # risky enough to veto, too distant for a confirmed save.
            path, _, goal = p.reward.attack.forecast[:3]
            self.assertTrue((-side*path[goal][:, 1] >= 5213.).all())
            self.assertFalse(p.reward.prior_target.any() or p.reward.prior_danger.any())
            torch.testing.assert_close(p.reward.incoming, torch.eye(2, dtype=torch.bool))
            self.assertFalse((p.reward.credits[fields, defender] > 0.).any())
            self.assertTrue((p.reward.fault[fields, defender] > 0).all())
            capture(p)
            self.assertTrue(p.x[fields, defender, 27].all())
            # A restart in only the first field clears only its pending fault.
            p.stop[0] = True
            f.touched.zero_()
            advance(p, regulation=True)
            self.assertFalse(p.reward.incoming[0].any() or p.reward.fault[0].any())
            self.assertTrue(p.reward.incoming[1, 1] and p.reward.fault[1, size])
            p.stop.fill_(True)
            p.pay(delta=torch.tensor([[0., 1.], [1., 0.]]))
            self.assertEqual(part(p, "ownGoal").count_nonzero(), 1)
            self.assertAlmostEqual(float(part(p, "ownGoal")[1, size]), -.6)

    def test_projected_save_uses_previous_position_spin_and_horizon(self):
        # Two banks with slightly different crossing times and two identical
        # rolls where only the one with spin actually curls inside the post.
        for regulation in (True, False):
            p = Play(2, 4)
            f = p.f
            f.ball[:, :6] = torch.tensor([[3880., -1450., 200., 2630., -1640., 100.],
                                          [3880., -1200., 200., 2630., -1640., 100.],
                                          [850., -4580., 93.15, 0., -390., 0.],
                                          [850., -4580., 93.15, 0., -390., 0.]])
            f.ball[2, 7] = -6.
            if regulation:
                capture(p)
                advance(p, regulation=True)
                self.assertFalse(p.reward.prior_target.any())
            capture(p)
            # The incoming path must be measured before the defender moves
            # the ball wide, including at the first replay handover tick.
            f.ball[:, 0] += 120.
            f.ball[:, 3:] = 0.
            f.ball[:, 4] = 500.
            f.touched[:, 0] = 1.
            advance(p, regulation=regulation)
            f.touched.zero_()
            for _ in range(5):
                self.assertFalse(part(p, "save").any())
                capture(p)
                f.ball[:, 1] += 500./15.
                advance(p, regulation=regulation)
            torch.testing.assert_close(part(p, "save")[:, 0], torch.tensor([.3, 0., .3, 0.]))
            self.assertFalse(part(p, "shot").any() or part(p, "forcedSave").any())
            p.reward.reset()
            self.assertFalse(p.reward.incoming.any() or p.reward.prior_danger.any())
