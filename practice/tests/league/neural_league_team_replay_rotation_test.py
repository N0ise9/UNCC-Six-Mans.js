"""Extra imitation priority for a demonstrated handoff and return to defense."""
from unittest import TestCase

import torch

from league_design_lessons import batches
from league_play_targets import PRIORITY
from tests.league.neural_league_team_replay_test import assess


HIT = 30


def rotation(mode=2, actor=0, partner=1):
    n = 90
    rows = torch.zeros(n, 16+2*mode*21)
    rows[:, 0] = torch.arange(n)/30.
    rows[:, 1] = mode
    rows[:, 3] = 155.-rows[:, 0]
    t = rows[:, 0]-1.
    sign = 1 if actor < mode else -1
    rows[:, 9] = 93.
    rows[:, 11] = sign*torch.where(t < 0., -800., 1200.)
    rows[:, 8] = t*rows[:, 11]
    cars = rows[:, 16:].view(n, 2*mode, 21)
    cars[..., 0] = -3000.
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    cars[..., 13] = 40.
    cars[..., 14] = .8
    cars[:, actor, 0] = 975.*sign
    cars[:, actor, 1] = (300.-1100.*t)*sign
    cars[:, actor, 4] = -1100.*sign
    cars[:, actor, 8:10] = torch.tensor([-sign, 1.]) * .5**.5
    cars[:, partner, 0] = 0.
    cars[:, partner, 1] = (1200.*t-110.)*sign
    cars[:, partner, 4] = 1200.*sign
    cars[:, partner, 8:10] = torch.tensor([sign, 1.]) * .5**.5
    return rows, cars


class ReplayRotation(TestCase):
    def test_only_the_recovering_driver_gets_active_return_frames(self):
        for mode, actor, partner in ((2, 0, 1), (2, 3, 2), (3, 2, 0), (3, 4, 5)):
            with self.subTest(mode=mode, actor=actor, partner=partner):
                rows, _ = rotation(mode, actor, partner)
                counts, change = assess(rows)
                self.assertEqual(counts["rotations"], 1)
                self.assertEqual(counts["rotationFrames"], int(change.gt(0).sum()))
                self.assertEqual(counts["passes"], 0)
                self.assertTrue((change[HIT-12:HIT+15, actor] > 1.49).all())
                self.assertFalse(change[:HIT-15].any())
                self.assertFalse(change[HIT+20:].any())
                self.assertFalse(change[:, torch.arange(2*mode) != actor].any())

    def test_split_counting_unknown_inputs_and_frozen_benchmark(self):
        rows, _ = rotation()
        full, change = assess(rows)
        split, result = assess(rows, (slice(0, HIT), slice(HIT, HIT+1), slice(HIT+1, None)))
        self.assertEqual(split, full)
        torch.testing.assert_close(result, change)
        masked, result = assess(rows, unknown=(HIT-5, 0))
        self.assertEqual(masked["rotationFrames"], full["rotationFrames"]-1)
        self.assertEqual(float(result[HIT-5, 0]), 0.)
        data = rows.numpy()
        counters = dict(passes=0, frames=0)
        plain, = batches(data, "cpu", large=True)
        checked, = batches(data, "cpu", large=True, passes=counters, validation=True)
        self.assertEqual(counters, dict(passes=0, frames=0))
        train, = batches(data, "cpu", large=True, passes=counters)
        self.assertEqual(counters["rotations"], 1)
        self.assertEqual(int((train.play[:, PRIORITY] > plain.play[:, PRIORITY]).sum()),
                         counters["rotationFrames"])
        for sample in (checked, train):
            for key in ("x", "history", "actions"):
                torch.testing.assert_close(getattr(sample, key), getattr(plain, key), equal_nan=True)

    def test_no_inactive_misdirected_interrupted_or_unproven_rotation(self):
        for error in ("duel", "rival", "idle", "coast", "wrong", "late", "unbeaten", "distant",
                      "teleport", "partner_jump", "collision", "crowded", "lost", "unknown", "bounce",
                      "ambiguous", "kickoff", "cut", "score", "gap", "before", "after"):
            with self.subTest(error=error):
                rows, cars = rotation(1 if error == "duel" else 2, partner=2 if error == "rival" else 1)
                if error == "idle":
                    cars[:, 0, 1] = 850.
                    cars[:, 0, 4] = 0.
                if error == "coast":
                    cars[:, 0, 14:] = 0.
                if error == "wrong":
                    cars[:, 0, 4] = 1100.
                if error == "late":
                    cars[:, 0, 1] = 850.-(rows[:, 0]-1.).clamp_min(0.)*300.
                if error == "unbeaten":
                    cars[:, 0, 1] -= 650.
                if error == "distant":
                    cars[:, 0, 0] = 3100.
                if error in ("teleport", "partner_jump"):
                    cars[HIT-4, int(error == "partner_jump"), 0] += 550.
                if error == "collision":
                    cars[HIT+5, 2, :3] = cars[HIT+5, 0, :3]
                if error == "crowded":
                    cars[HIT+23, 1, :3] = cars[HIT+23, 0, :3]
                if error == "lost":
                    rows[HIT+15:, 11] = -900.
                    cars[HIT+15, 2, :3] = rows[HIT+15, 7:10]
                if error == "bounce":
                    rows[HIT-10, 10] = 400.
                if error == "ambiguous":
                    cars[HIT, 2, :3] = rows[HIT, 7:10]
                if error == "kickoff":
                    rows[:, 6] = 1.
                if error == "cut":
                    rows[HIT-4:, 2] = 1.
                if error == "score":
                    rows[HIT+21:, 4] = 1.
                if error == "gap":
                    rows[HIT+18:, 0] += .25
                if error == "before":
                    rows = rows[HIT-8:]
                if error == "after":
                    rows = rows[:HIT+23]
                counts, change = assess(rows, unknown=(slice(None), 0) if error == "unknown" else None)
                self.assertEqual(counts.get("rotations", 0), 0)
                self.assertFalse(change.any())
