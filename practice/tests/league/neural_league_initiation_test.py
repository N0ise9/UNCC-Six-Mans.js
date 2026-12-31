"""Verify which replay decisions can teach a competitive press."""
from unittest import TestCase

import torch

from league_fuel import DEMO
from league_large_cpu import INPUTS
from league_large_lessons import initiation_loss


def examples(count):
    x = torch.zeros(count, INPUTS)
    x[:, 10:12] = 1.
    return x, torch.zeros(count, 3), torch.zeros(count, 3)


class Initiation(TestCase):
    def test_rank_starts_over_confusable_waits_without_rewarding_universal_presses(self):
        x, prior, y = examples(4)
        y[0] = 1.
        score = torch.full_like(y, .5)
        score[1] = 1.
        score.requires_grad_()
        base = initiation_loss(score, x, prior, y)
        base.backward()
        self.assertTrue((score.grad[0] < 0).all())
        self.assertTrue((score.grad[2:] > 0).all())
        self.assertTrue((score.grad[1] > score.grad[2]).all())
        torch.testing.assert_close(score.grad.sum(0), torch.zeros(3))
        torch.testing.assert_close(base, initiation_loss(score+3., x, prior, y))
        self.assertLess(initiation_loss(score-score.grad, x, prior, y), base)

    def test_separate_takeoffs_and_second_jumps_even_when_air_starts_dominate(self):
        x, prior, y = examples(90)
        x[10:, 11] = 0.
        x[10:, -9] = 1.
        y[:8, 0] = 1.
        y[10:-1, 0] = 1.
        score = torch.full_like(y, .5, requires_grad=True)
        initiation_loss(score, x, prior, y).backward()
        self.assertLess(score.grad[0, 0], 0.)
        torch.testing.assert_close(score.grad[:8, 0].sum(), score.grad[10:-1, 0].sum())
        torch.testing.assert_close(score.grad[:10, 0].sum(), torch.tensor(0.))
        self.assertFalse(score.grad[:, 1:].any())

    def test_missed_starts_get_a_bounded_margin_without_encouraging_extra_air_jumps(self):
        x, prior, y = examples(4)
        x[2:, 11] = 0.
        x[2:, -9] = 1.
        y[::2] = 1.
        low = torch.full_like(y, -.5, requires_grad=True)
        high = torch.full_like(y, .5, requires_grad=True)
        initiation_loss(low, x, prior, y).backward()
        initiation_loss(high, x, prior, y).backward()
        self.assertTrue((low.grad[0] < high.grad[0]).all())
        self.assertTrue((low.grad[2, 1:] < high.grad[2, 1:]).all())
        torch.testing.assert_close(low.grad[2, 0], high.grad[2, 0])
        torch.testing.assert_close(low.grad[1::2], high.grad[1::2])

    def test_missing_held_impossible_and_disputed_inputs_do_not_create_examples(self):
        x, prior, y = examples(10)
        y[0] = 1.
        prior[2] = 1.
        x[3, -12:-9] = 1.
        prior[4] = torch.nan
        y[5] = torch.nan
        x[6, 13] = 1.
        x[7, DEMO] = 1.
        x[8, 10] = 0.
        x[9, 11] = 0.
        score = torch.zeros_like(y, requires_grad=True)
        initiation_loss(score, x, prior, y).backward()
        self.assertFalse(score.grad[2:8].any())
        self.assertEqual(score.grad[8, 1], 0.)
        self.assertFalse(score.grad[9].any())
        self.assertTrue((score.grad[1] > 0).all())

    def test_airborne_prelanding_slides_are_valid_but_spent_jumps_are_not(self):
        x, prior, y = examples(2)
        x[:, 11] = 0.
        y[0] = 1.
        score = torch.zeros_like(y, requires_grad=True)
        initiation_loss(score, x, prior, y).backward()
        self.assertFalse(score.grad[:, 0].any())
        self.assertTrue((score.grad[0, 1:] < 0).all())

    def test_graph_warmup_and_incomplete_tails_have_finite_zero_gradients(self):
        for n in (1, 2048):
            for value in (0., 1., torch.nan):
                x, prior, y = examples(n)
                y.fill_(value)
                score = torch.full_like(y, -11., requires_grad=True)
                loss = initiation_loss(score, x, prior, y)
                self.assertEqual(loss, 0.)
                loss.backward()
                self.assertFalse(score.grad.any())
