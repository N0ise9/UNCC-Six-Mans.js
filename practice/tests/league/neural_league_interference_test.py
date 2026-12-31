"""A clear shot taken off frame must be a loss for the interfering attacker."""
from unittest import TestCase

import torch

from gpu_match import HZ
from tests.league.neural_league_defensive_veto_test import advance, capture
from tests.league.neural_league_outcomes_test import Play
from tests.league.neural_league_rewards_test import part


def setup(size=2, n=2):
    p = Play(size, n)
    f = p.f
    fields = torch.arange(n)
    side = fields % 2
    sign = (1-2*side).float()
    driver = (side+1)*size-1
    f.ball[:, 1] = sign*3560.
    f.ball[:, 4] = sign*2200.
    c = f.cars
    c[..., 2], c[..., 9], c[..., 14], c[..., 16] = 17., 1., 1., 1.
    c[fields, driver, 0], c[fields, driver, 1] = -205.*sign, 3570.*sign
    c[fields, driver, 3], c[fields, driver, 4] = 1250.*sign, 340.*sign
    c[fields, driver, 9] = sign
    return p, fields, driver, sign


def move(p, *, regulation=True):
    f = p.f
    f.ball[:, :2] += f.ball[:, 3:5]/HZ
    f.cars[..., :2] += f.cars[..., 3:5]/HZ
    value = advance(p, regulation=regulation)
    torch.testing.assert_close(value, p.reward.credits.sum(-1))
    f.touched.zero_()


def deflect(p, fields, driver, sign, *, regulation=True):
    # Before the touch the shot will cross centrally in about 0.75 s.
    # The new velocity takes it wide, with the car close enough to carry.
    capture(p)
    p.f.ball[:, 3], p.f.ball[:, 4] = sign*1350., sign*400.
    p.f.touched[fields, driver] = 1.
    move(p, regulation=regulation)


class ShotInterference(TestCase):
    def test_only_the_spoiler_pays_once_in_regulation_and_first_replay_window(self):
        for size in (1, 2, 3):
            for regulation in (False, True):
                p, fields, driver, sign = setup(size)
                if regulation:
                    capture(p)
                    move(p)
                    self.assertTrue(p.reward.prior_target[fields, fields].all())
                deflect(p, fields, driver, sign, regulation=regulation)
                self.assertTrue((p.reward.interference.pending[fields, driver] == HZ-1).all())
                self.assertFalse(part(p, "shot").any())
                for age in range(1, HZ+2):
                    capture(p)
                    if age == 3:
                        p.f.touched[fields, driver] = 1.  # Same-car follow-through.
                    move(p, regulation=regulation)
                    expected = torch.zeros_like(p.f.touched)
                    if age == HZ-1:
                        expected[fields, driver] = -.15
                    torch.testing.assert_close(part(p, "shot"), expected)
                    self.assertFalse(part(p, "possession").any() or part(p, "pressure").any())
                self.assertFalse(p.reward.interference.pending.any())

    def test_uncertain_intercept_collision_or_intact_goal_path_never_starts_a_debit(self):
        p, fields, driver, sign = setup(2, 10)
        f = p.f
        rival = 2-(fields % 2)*2
        f.cars[0, rival[0], :2] = torch.tensor([0., 4700.])  # Keeper reaches the shot.
        f.cars[1, rival[1], :2] = torch.tensor([380., -3670.])  # Nearby challenge.
        f.ball[2, 0] = 720.  # Near post.
        f.ball[3, 4] = -1150.  # Distant crossing.
        f.ball[4, 0] = 930.  # Rebound.
        f.events = torch.zeros(f.n, f.c, 7)
        capture(p)
        move(p)
        capture(p)
        f.touched[fields, driver] = 1.
        f.touched[5, rival[5]] = 1.
        f.events[6, driver[6], 2] = 1.
        f.ball[:, 3], f.ball[:, 4] = sign*1350., sign*400.
        f.ball[7:9, 3] = sign[7:9]*200.
        f.ball[7, 4] = sign[7]*3000.  # Faster finish.
        f.ball[8, 4] = sign[8]*1500.  # Slower redirect, still going in.
        f.touched[9].zero_()  # No human or agent contact.
        move(p)
        self.assertFalse(p.reward.interference.pending.any())
        self.assertFalse((part(p, "shot") < 0.).any())

    def test_second_chance_receipt_contest_and_restart_cancel_only_their_own_field(self):
        p, fields, driver, sign = setup(2, 6)
        f = p.f
        capture(p)
        move(p)
        deflect(p, fields, driver, sign)
        self.assertTrue((p.reward.interference.pending[fields, driver] > 0).all())
        capture(p)
        f.touched[0, driver[0]-1] = 1.  # Receiver.
        f.touched[1, 0] = 1.  # Rival intervention.
        f.ball[2, 3:5] = torch.tensor([0., 2400.])  # Scoring line restored.
        f.touched[2, driver[2]] = 1.
        p.stop[3] = True
        f.cars[4, driver[4], 18] = 1.  # Demolition.
        move(p)
        self.assertFalse(p.reward.interference.pending[:5].any())
        self.assertEqual(p.reward.interference.pending[5, driver[5]], HZ-2)
        p.reward.reset()
        self.assertFalse(p.reward.interference.pending.any())
        self.assertTrue((p.reward.interference.crossing > 1.).all())
