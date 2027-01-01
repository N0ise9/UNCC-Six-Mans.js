"""Test replay evidence and actual button-plus-stick execution separately."""
from unittest import TestCase

import torch

from league_fuel import DEMO
from league_imitation import _targets
from league_large_accuracy import LargeAccuracy, Validation
from league_reconstruction import reconstruct
from league_second_jump import objective
from match_freedom import INPUTS
from tests.league.neural_league_reconstruction_test import _controls
from tests.league.neural_league_replay_air_test import _coast


def _packet(rows):
    return reconstruct(rows, _targets(rows, infer_air=False)[0])[:, 0]


def _ready(n):
    x = torch.zeros(n, INPUTS)
    x[:, -9] = 1.
    return x, torch.zeros(n), torch.zeros(n, 8)


class Impulses(TestCase):
    def test_lower_upright_dodges_recover_direction_through_repeated_body_packets(self):
        rows, expected = _controls()
        for i in (0, 6, 12, 18, 24):
            # RocketSim truth in car-relative axes, before the first visible
            # change. The replicated press arrives ahead of the body update.
            part = rows[5*i:5*i+5].clone()
            part[:, 18] -= 165.
            for copies in range(4):
                packet = torch.cat((part[:3], part[2:3].expand(copies, -1), part[3:]))
                packet[:, 0] = torch.arange(len(packet))/30.
                y = _packet(packet)
                self.assertEqual(y[:, 5].sum(), 1)
                self.assertEqual(y[2, 5], 1)
                if copies <= 2:
                    torch.testing.assert_close(y[2, 2:5], expected[i], atol=.025, rtol=0.)
                else:
                    self.assertTrue(y[2, 2:5].isnan().all())

    def test_no_directions_through_contacts_cuts_stale_markers_or_floor(self):
        row = _controls()[0][:5]
        repeat = torch.cat((row[:3], row[2:3], row[3:]))
        repeat[:, 0] = torch.arange(len(repeat))/30.
        self.assertTrue(_packet(repeat)[2, 2:5].isfinite().all())
        for col, value in ((16, 1.), (18, 39.), (2, 10.), (36, 0.), (35, 1.),
                           (32, 1.), (23, 1.), (4, 1.)):
            damaged = repeat.clone()
            damaged[3, col] = value
            self.assertTrue(_packet(damaged)[2, 2:5].isnan().all(), col)
        low = repeat.clone()
        low[:, 18] = 40.
        self.assertTrue(_packet(low)[2, 2:5].isnan().all())
        contact = repeat.clone()
        contact[3, 7:10] = contact[3, 16:19]
        self.assertTrue(_packet(contact)[2, 2:5].isnan().all())

    def test_coasting_cannot_turn_a_button_without_an_impulse_into_a_neutral_jump(self):
        rows = torch.tensor(_coast())
        self.assertTrue(_packet(rows)[0, 2:5].isfinite().all())
        rows[0, 32] = 1.
        self.assertTrue(_packet(rows)[0, 2:5].isnan().all())


class Execution(TestCase):
    def test_timing_and_heading_gradients_preserve_legal_backflips_and_waiting_axes(self):
        x, prior, y = _ready(9)
        y[1:, 5] = 1.
        y[1, 2], y[2, 2] = -1., 1.
        y[4, 2:5] = torch.nan
        y[5:, 3] = 1.
        logits = torch.zeros(9, requires_grad=True)
        axes = torch.tensor([[1., 0., 0.], [1.07, 0., 0.], [-1., 0., 0.],
                             [.2, .2, .2], [1., 0., 0.], [0., 1., 0.],
                             [0., 0., 1.], [0., .6, .4], [0., 1., -1.]], requires_grad=True)
        loss, known = objective(x, prior, y, logits, axes)
        loss.backward()
        self.assertEqual(known.tolist(), [False, True, True, True, False, True, True, True, True])
        self.assertGreater(logits.grad[0], 0.)
        self.assertTrue((logits.grad[1:] < 0).all())
        self.assertGreater(axes.grad[1, 0], 0.)
        self.assertLess(axes.grad[2, 0], 0.)
        self.assertTrue((axes.grad[3] > 0.).all())
        self.assertLess(axes.grad[-1, 2], 0.)
        self.assertFalse(axes.grad[[0, 4, 5, 6, 7]].any())
        self.assertLess(objective(x, prior, y, logits-logits.grad, axes-axes.grad)[0], loss)

    def test_absent_ineligible_or_disputed_actions_never_supply_gradients(self):
        x, prior, y = _ready(8)
        y[:, 2], y[:, 5] = 1., 1.
        x[0, 11], x[1, -9], x[2, DEMO], x[3, 13] = 1., 0., 1., 1.
        x[4, -12], prior[5], prior[6], y[7, 5] = 1., 1., torch.nan, torch.nan
        logits = torch.zeros(8, requires_grad=True)
        axes = torch.zeros(8, 3, requires_grad=True)
        loss, known = objective(x, prior, y, logits, axes)
        loss.backward()
        self.assertEqual(loss, 0.)
        self.assertFalse(known.any() or logits.grad.any() or axes.grad.any())

    def test_autonomous_exact_packet_counts_ignore_unknowns_and_legacy_scores(self):
        x, prior, y = _ready(11)
        y[1:, 5] = 1.
        y[1:4, 2], y[4, 3] = -1., 1.
        y[7, 2:5] = torch.nan
        y[8, 2], y[9, 2] = 1., -1.
        y[10, 5] = torch.nan
        issued = torch.tensor([[1., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [-1., 0., 0.],
                               [0., .2, .4], [.1, .2, .1], [0., 1., -1.], [1., 0., 0.],
                               [1., 0., 0.], [-.6, .6, 0.], [1., 0., 0.]])

        def policy(x, history):
            raw = x.new_zeros(len(x), 14)
            raw[:, 2:5] = torch.atanh(issued/1.1)
            raw[:, 10] = 1.
            raw[2, 10] = -1.
            return raw, None

        data = Validation(x, torch.zeros(len(x), 1), y, prior[:, None].expand_as(y))
        acc = LargeAccuracy()
        row = acc.measure(policy, data, torch.zeros(3)).tolist()
        legacy = row[:LargeAccuracy.channels]
        self.assertNotIn("secondJump", LargeAccuracy([legacy]).result())
        result = LargeAccuracy([legacy, row]).result()["secondJump"]
        self.assertEqual(result, dict(games=1, opportunities=10, waits=1, presses=9,
            predicted=9, timed=8, falsePress=1, falseBack=1, known=8, matched=4,
            wrong=3, missed=1, directional=6, neutral=2, matchedDirectional=3,
            matchedNeutral=1, wrongBack=1))
