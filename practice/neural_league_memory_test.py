"""Outcome attribution for the active league. Only practice calls remember()."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from competitive_memory import AFTER, SELF, remember
from match_freedom import INPUTS
from match_policy import BASE_WIDTH, N
from match_retention import LENGTH, Retention


T = LENGTH+3
START = T-LENGTH+1
KINDS = ("shot", "save", "aerial", "challenge", "recovery")


def wave(kinds=KINDS, size=1):
    shape = (T+AFTER+4, len(kinds)*size)
    b = SimpleNamespace(x=torch.zeros((*shape, INPUTS)), executed=torch.zeros((*shape, 8)))
    for key in ("terminal", "touched", "goals", "conceded", "contested", "policy", "learner"):
        setattr(b, key, torch.zeros(shape, dtype=torch.bool))
    b.policy.fill_(True)
    b.learner.fill_(True)
    b.executed[..., 0] = .75
    b.executed[..., 1] = -.135
    for i, kind in enumerate(kinds):
        seat = i*size
        x = b.x[:, seat]
        x[:, 0] = i*.07
        x[:, 2] = 17./2050
        x[:, 4] = 1300./2300
        x[:, 7] = x[:, 11] = x[:, SELF+11] = 1.
        x[:, BASE_WIDTH-N:BASE_WIDTH] = .35
        x[:, -8:] = .55
        if kind == "recovery":
            # A short, controlled roll before landing with momentum.
            x[:T+1, 11] = 0.
            x[:T+1, 2] = torch.linspace(480., 41., T+1)/2050
            x[:T+1, 5] = -.28
            x[:T+1, SELF+11] = torch.linspace(-.5, 1., T+1)
            b.executed[:T+1, seat, 4] = .8
            continue
        b.touched[T, seat] = True
        x[:, 16] = (torch.arange(len(x))-T)*.01+.012
        x[T+1:, 19] = 1600./6000
        if kind == "shot":
            b.goals[T+5, seat] = b.terminal[T+5, seat] = True
        if kind == "save":
            x[:, 1] = -4200./5200
            x[:T+1, 19] = -1400./6000
            x[:T+1, 27] = 1.
        if kind == "aerial":
            x[:, 2] = 670./2050
            x[:, 11] = 0.
            b.executed[:T+1, seat, 2] = -.63
        if kind == "challenge":
            x[:, 58] = 1.
            x[T, 60] = 400./10400
            x[:, 61] = x[:, 2]
            x[:, 63] = -1500./2300
    return b


class VerifiedPractice(TestCase):
    def test_one_per_kind_uses_actual_preceding_commands_and_keeps_rollout_unchanged(self):
        for size in (1, 2, 3):
            b = wave(KINDS*2, size)
            prior = b.x.clone()
            memory = Retention()
            self.assertEqual(remember(memory, b, size), 5)
            self.assertEqual(remember(memory, b, size), 0)
            self.assertTrue(torch.equal(b.x, prior))
            restored = Retention(memory.state())
            self.assertEqual(restored.report()["byKind"], dict.fromkeys(KINDS, 1))
            for source, kind, obs, controls in restored.entries:
                self.assertEqual(source, "autonomous")
                self.assertFalse(obs[:, -8:].any())
                self.assertFalse(obs[:, BASE_WIDTH-N:BASE_WIDTH].any())
                seat = KINDS.index(kind)*size
                np.testing.assert_array_equal(controls, b.executed[START:T+1, seat].numpy())
                np.testing.assert_array_equal(obs[:, :28], prior[START:T+1, seat, :28].half().numpy())

    def test_no_opponent_passive_demo_assisted_only_reset_or_failed_credit(self):
        for reason in ("opponent", "swapped", "demo", "kickoff", "reset", "conceded",
                       "stolen", "noInput", "assisted", "infinite", "nan"):
            with self.subTest(reason=reason):
                b = wave()
                if reason == "opponent":
                    b.learner.zero_()
                if reason == "swapped":
                    b.learner[START] = False
                if reason == "demo":
                    b.x[T-2, :, SELF+17] = 1.
                if reason == "kickoff":
                    b.x[T-3, :, 13] = 1.
                if reason == "reset":
                    b.terminal[T+2] = True
                if reason == "conceded":
                    b.conceded[T+2] = True
                if reason == "stolen":
                    b.contested[T+2] = True
                if reason == "noInput":
                    b.executed.zero_()
                if reason == "assisted":
                    b.policy.zero_()
                if reason == "infinite":
                    b.executed[T-1, :, 1] = torch.inf
                if reason == "nan":
                    b.x[T-1, :, 10] = torch.nan
                self.assertEqual(remember(Retention(), b, 1), 0)

    def test_transfer_requires_a_clean_single_touch_and_a_sustained_result(self):
        for reason in ("redirect", "double", "rival", "carStopped", "noTravel", "danger",
                       "returned", "deflection", "ending"):
            with self.subTest(reason=reason):
                b = wave(("save", "challenge", "aerial"), 2)
                if reason == "redirect":
                    b.touched[T+1, 1::2] = True
                if reason == "double":
                    b.touched[T, 1::2] = True
                if reason == "rival":
                    b.contested[T] = True
                if reason == "carStopped":
                    b.x[T, :, 4] = 0.
                if reason == "noTravel":
                    b.x[T+AFTER, :, 16] = b.x[T, :, 16]
                if reason == "danger":
                    b.x[T+4, :, 27] = 1.
                if reason == "returned":
                    b.x[T+AFTER, :, 19] = -.2
                if reason == "deflection":
                    b.x[T+1, :, 19] = .03
                if reason == "ending":
                    for key, tensor in vars(b).items():
                        setattr(b, key, tensor[:T+AFTER])
                self.assertEqual(remember(Retention(), b, 2), 0)

    def test_require_specific_mechanics(self):
        for kind, column, value in (
            ("save", 27, 0.), ("save", 1, .3), ("save", 19, -.04),
            ("challenge", 58, 0.), ("challenge", 60, .2), ("challenge", 63, .35),
            ("challenge", 69, 1.), ("aerial", 11, 1.), ("aerial", 2, .1),
            ("recovery", SELF+11, 1.), ("recovery", 4, .2), ("recovery", 5, .1)
        ):
            with self.subTest(kind=kind, column=column):
                b = wave((kind,))
                b.x[:T+1 if kind == "save" else None, :, column] = value
                self.assertEqual(remember(Retention(), b, 1), 0)
        b = wave(("aerial", "recovery"))
        b.executed[..., 2:5] = 0.
        self.assertEqual(remember(Retention(), b, 1), 0)
        b = wave(("recovery",))
        b.x[T+3, :, 11] = 0.
        self.assertEqual(remember(Retention(), b, 1), 0)

    def test_saving_an_opponent_shot_wide_needs_sustained_clearance(self):
        for side in (-1., 1.):
            b = wave(("save",))
            b.contested[T-2] = True  # rival struck the initial shot
            b.x[T+1:, :, 19] = -.02
            b.x[T+1:, :, 16] = b.x[T, :, 16]-.01
            b.x[T+1:, :, 18] = side*.5
            b.x[T+1:, :, 15] = side*torch.arange(1, len(b.x)-T)[:, None]*200./8200.
            self.assertEqual(remember(Retention(), b, 1), 1)
            b.x[T+AFTER, :, 18] *= -1  # ball is coming back into the middle
            self.assertEqual(remember(Retention(), b, 1), 0)

    def test_wave_includes_clean_shot_after_earlier_reset_but_no_cross_play_credit(self):
        b = wave(("shot",))
        b.terminal[START-1] = True
        self.assertEqual(remember(Retention(), b, 1), 1)
        b.terminal[START] = True
        self.assertEqual(remember(Retention(), b, 1), 0)

    def test_half_step_preserves_edges_and_averages_only_compatible_analog_inputs(self):
        b = wave()
        b.mid_active = torch.ones_like(b.policy)
        b.mid_action = b.executed.clone()
        b.mid_action[T, :, 0] = 1.2  # sampled, execution clamps to 1
        b.mid_action[T-2, :, 1] = -.27
        b.mid_action[T-1, :, 6] = 1.  # no fuel at either boundary
        b.mid_action[START, :, 5] = 1.
        b.mid_active[START] = False
        b.mid_action[T+1, :, 5] = 1.  # outcome is observed, never replayed
        memory = Retention()
        self.assertEqual(remember(memory, b, 1), 5)
        actions = memory.export()[1]
        np.testing.assert_allclose(actions[:, -1, 0], .875)
        np.testing.assert_allclose(actions[:, -3, 1], -.2025)
        self.assertFalse(actions[..., 5:].any())
        self.assertTrue((b.executed[..., 0] == .75).all())

    def test_half_step_cannot_hide_a_jump_edge_reversal_or_a_pad_pickup(self):
        for axis, value in ((0, .1), (1, .15), (1, torch.nan), (5, 1.), (6, 1.), (7, 1.)):
            with self.subTest(axis=axis, value=value):
                b = wave()
                b.mid_active = torch.ones_like(b.policy)
                b.mid_action = b.executed.clone()
                b.mid_action[START+1, :, axis] = value
                b.x[START+2, :, 10] = .11
                self.assertEqual(remember(Retention(), b, 1), 0)
                b.mid_active[START+1] = False
                self.assertEqual(remember(Retention(), b, 1), 5)
