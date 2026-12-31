"""Only verified moving controls earn extra imitation weight."""
from unittest import TestCase
from unittest.mock import patch

import torch

from league_design_lessons import batches
from league_design_targets import targets
import league_play_targets as play


HIT = 30


def carry(mode=2, seat=0, *, hz=30, speed=850., speed_before=0., y=0.):
    rows = torch.zeros(100, 16+42*mode)
    t = torch.arange(len(rows))/hz
    rows[:, 0], rows[:, 1], rows[:, 3] = t, mode, 145.-t
    sign = 1 if seat < mode else -1
    ball = rows[:, 7:13]
    ball[:, 2] = 93.
    ball[:, 4] = torch.where(t < t[HIT], speed_before, speed)*sign
    ball[:, 1] = (t-t[HIT])*ball[:, 4]+y*sign
    cars = rows[:, 16:].view(len(rows), 2*mode, 21)
    cars[..., 0] = -3000.
    cars[..., 2], cars[..., 9], cars[..., 13], cars[..., 14] = 17., 1., 50., 1.
    cars[:, seat, 0] = 0.
    cars[:, seat, 1] = ((t-t[HIT])*speed+y-140.)*sign
    cars[:, seat, 4] = speed*sign
    return rows, cars


def weight(rows, unknown=None):
    actions, _, labels = targets(rows)
    if unknown is not None:
        actions[unknown] = torch.nan
    before, raw = labels.clone(), actions.clone()
    play.emphasize_control(rows, actions, labels)
    change = labels[..., play.PRIORITY]-before[..., play.PRIORITY]
    labels[..., play.PRIORITY] = before[..., play.PRIORITY]
    torch.testing.assert_close(labels, before, equal_nan=True)
    torch.testing.assert_close(actions, raw, equal_nan=True)
    return change


class ControlReplayTests(TestCase):
    def test_setup_and_carry_only_for_verified_player_in_both_directions(self):
        for mode, seat, hz in ((1, 0, 20), (1, 1, 60), (2, 3, 30), (3, 1, 30), (3, 4, 60)):
            with self.subTest(mode=mode, seat=seat, hz=hz):
                rows, _ = carry(mode, seat, hz=hz)
                # A soft adjustment after the initial hit needs no new large impulse.
                rows[HIT+4:, 11] *= .95
                extra = weight(rows, HIT+7)
                self.assertFalse(extra[HIT+7].any())
                self.assertFalse(extra[:HIT-int(.4*hz)].any())
                self.assertAlmostEqual(float(extra[HIT-2, seat]), .75, places=5)
                self.assertAlmostEqual(float(extra[HIT+8, seat]), 1.5, places=5)
                self.assertLessEqual(extra.max(), 1.50001)
                extra[:, seat] = 0.
                self.assertFalse(extra.any())

    def test_no_handoff_or_reacquisition_after_losing_control(self):
        for cause in ("rival", "ally", "gap", "score", "cut", "missing", "teleport", "kickoff"):
            with self.subTest(cause=cause):
                rows, cars = carry()
                at = HIT+5
                if cause in ("rival", "ally"):
                    cars[at, 2 if cause == "rival" else 1, :3] = rows[at, 7:10]
                elif cause == "gap":
                    cars[at, 0, 0] = 350.
                elif cause == "score":
                    rows[at:, 4] = 1.
                elif cause == "cut":
                    rows[at:, 2] = 1.
                elif cause == "missing":
                    rows[at:, 0] += .1
                elif cause == "teleport":
                    rows[at:, 8] += 800.
                    cars[at:, 0, 1] += 800.
                else:
                    rows[:, 6] = 1.
                self.assertFalse(weight(rows).any())

    def test_proximity_camping_backwards_play_and_blocking_a_shot_do_not_qualify(self):
        for speed, before, y in ((900., 900., 0.), (0., 520., 0.), (-720., 0., -1800.),
                                 (750., 1800., 3600.)):
            for side in (0, 1):
                rows, _ = carry(1, side, speed=speed, speed_before=before, y=y)
                self.assertFalse(weight(rows).any())
        rows, cars = carry()
        cars[HIT:, 0, 1] = cars[HIT, 0, 1].clone()
        self.assertFalse(weight(rows).any())

    def test_turning_away_retains_motion_label_but_not_a_priority_bonus(self):
        rows, cars = carry(1, speed=0.)
        cars[:, 0, 1] = -450.-(torch.arange(len(rows))-20).abs()*35.
        _, _, labels = targets(rows)
        self.assertEqual(labels[10, 0, play.LABELS+play.REGRESSION+6], 1.)
        self.assertEqual(labels[10, 0, play.PRIORITY], 1.)
        self.assertFalse(weight(rows).any())

    def test_only_training_weights_change(self):
        frames = carry()[0].numpy()
        with patch.object(play, "emphasize_control") as hook:
            held, = batches(frames, "cpu", large=True, validation=True)
            hook.assert_not_called()
            plain, = batches(frames, "cpu", large=True)
        trained, = batches(frames, "cpu", large=True)
        for values in (held, trained):
            for key in ("x", "history", "actions"):
                torch.testing.assert_close(getattr(values, key), getattr(plain, key), equal_nan=True)
        self.assertTrue((trained.play[:, play.PRIORITY] > plain.play[:, play.PRIORITY]).any())
        trained.play[:, play.PRIORITY] = plain.play[:, play.PRIORITY]
        torch.testing.assert_close(trained.play, plain.play, equal_nan=True)
