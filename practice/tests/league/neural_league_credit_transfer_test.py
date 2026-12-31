"""Control availability, temporal labels and scores during a forced absence."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from league_design_sim import Step, advantage, settle_demos
from league_execution import button_mask
from league_play_lessons import driving_errors
from league_sequences import SequenceLessons
from tests.league.neural_league_sequences_test import FourRuns


def rows(ticks=5, seats=4):
    z = torch.zeros(seats)
    active = torch.ones(seats, dtype=torch.bool)
    return [Step(z, z, z, z, z, z, z, z.clone(), active.clone(), active.clone(), ~active)
            for _ in range(ticks)], torch.zeros(ticks, 1, seats, 2)


class DemoSettlement(TestCase):
    def test_score_before_respawn_is_discounted_once_without_a_phantom_action(self):
        batch, ledger = rows()
        batch[0].earned[:2] = -.05
        batch[0].terminal[:2] = True
        for sample in batch[1:4]:
            sample.active[:2] = False
            sample.terminal[:2] = True
        ledger[1, ..., 1] = -.18  # an opponent took control, no score
        ledger[2, ..., 0] = 1.
        ledger[2, ..., 1] = torch.tensor([8., -7.6, 8., -7.])
        batch[2].earned[:] = ledger[2, 0, :, 1]
        ledger[3, ..., 0] = 1.
        ledger[3, ..., 1] = -5.  # never reach the following play
        taught = settle_demos(batch, list(ledger))
        result = advantage(taught, torch.zeros(4), gamma=.996, trace=.98).view(5, 4)
        expected = -.05+.996**2*torch.tensor([8., -7.6])
        torch.testing.assert_close(result[0, :2], expected)
        self.assertFalse(result[1:4, :2].any())
        torch.testing.assert_close(batch[0].earned[:2], torch.full((2,), -.05))
        torch.testing.assert_close(taught[2].earned, batch[2].earned)
        self.assertFalse(taught[0].earned[2:].any())

    def test_no_double_credit_after_same_tick_goal_respawn_timeout_or_window_cut(self):
        batch, ledger = rows()
        batch[0].terminal[:] = True
        batch[0].earned[0] = 6.
        ledger[0, 0, 0] = torch.tensor([1., 6.])
        for r in batch[1:]:
            r.active[:] = False
        batch[2].active[1] = True
        ledger[2, 0, 2, 0] = 1.  # scoreless timeout
        ledger[3, 0, :3, 0] = 1.
        ledger[3, 0, :3, 1] = -5.
        for a, b in zip(batch, settle_demos(batch, list(ledger)), strict=True):
            torch.testing.assert_close(a.earned, b.earned)


class ButtonEvidence(TestCase):
    def test_no_false_edges_and_no_cross_clip_continuity(self):
        x = torch.zeros(3, 5, 32)
        x[..., 10:12] = 1.
        y = torch.zeros(3, 5, 3)
        y[0, 2, 1:] = 1.
        y[1, 2:4, 1:] = 1.
        y[2, 3:, 1:] = 1.
        x[:, 1:, -12:-9] = y[:, :-1]
        valid = torch.ones(3, 5, dtype=torch.bool)
        valid[-1, -1] = False
        teach = button_mask(x, y, valid)
        self.assertFalse(teach[0, 2:4, 1:].any())
        self.assertTrue(teach[1, 2:4, 1:].all())
        self.assertFalse(teach[2, 3:, 1:].any())

    def test_one_slot_takeoff_release_and_dodge_are_kept(self):
        x = torch.zeros(1, 5, 32)
        x[0, 0, 11] = 1.
        x[0, 1:, 5] = .3
        x[0, :3, -9] = 1.
        buttons = torch.zeros(1, 5, 3)
        buttons[0, (0, 2), 0] = 1.
        x[:, 1:, -12:-9] = buttons[:, :-1]
        teach = button_mask(x, buttons)
        self.assertTrue(teach[0, :3, 0].all())
        self.assertFalse(teach[0, 3:, 0].any())

    def test_unavailable_press_and_inaction_have_zero_button_gradient(self):
        x = torch.zeros(2, 5, 32)
        y = torch.zeros(2, 5, 8)
        y[0, :, 5:] = 1.
        teach = button_mask(x, y[..., 5:])
        self.assertFalse(teach.any())
        student = SimpleNamespace(model=SimpleNamespace(name="ordinary"), bias=torch.zeros(3))
        raw = torch.zeros(10, 14, requires_grad=True)
        loss = driving_errors(student, x.flatten(0, 1), None, raw, y.flatten(0, 1), teach.flatten(0, 1))
        loss.sum().backward()
        self.assertFalse(raw.grad[:, 10:13].any())

    def test_genuine_boost_timing_survives_and_dry_commands_remain_unknown(self):
        r = FourRuns()
        r.pay(74, 2, "shot", .15)
        r.rows[22].a[:, 6] = 1.
        r.rows[22].x[:, -11] = 1.
        r.rows[22].mid[:, -11] = 1.
        for dry in (False, True):
            if dry:
                for row in r.rows:
                    row.x[:, 10] = row.mid[:, 10] = 0.
            q = SequenceLessons()
            r.teach(q)
            _, _, y, teach, timing, _ = q.banks["attack"][0]
            self.assertTrue(y[1:3, 6].eq(1.).all())
            if dry:
                self.assertFalse(teach[:, 1].any())
                self.assertTrue(timing[:, 1::3].isnan().all())
            else:
                self.assertTrue(teach[1:3, 1].all())
                self.assertEqual(float(timing[0, 1]), 1.)
