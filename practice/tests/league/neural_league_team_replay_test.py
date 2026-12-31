"""The outcome of a clean pass can change weights, never observations or inputs."""
from unittest import TestCase

import torch

from league_design_lessons import batches
from league_design_targets import targets
from league_play_targets import PRIORITY
from league_team_replay import emphasize


SEND, RECEIVE = 30, 54


def sequence(mode=2, sender=0, receiver=1, *, speed=2200.):
    rows = torch.zeros(96, 16+2*mode*21)
    tick = torch.arange(len(rows))
    rows[:, 0] = tick/30.
    rows[:, 1] = mode
    rows[:, 3] = 132.-rows[:, 0]
    side = 1 if sender < mode else -1
    ball = rows[:, 7:13]
    ball[:, :3] = torch.tensor([1600., 0., 93.])
    ball[SEND:RECEIVE, 3:5] = torch.tensor([-1200., 1200.])
    ball[RECEIVE:, 3:5] = torch.tensor([-420., speed])
    ball[1:, :2] += ball[:-1, 3:5].cumsum(0)/30.
    ball[:, [0, 1, 3, 4]] *= side
    cars = rows[:, 16:].view(len(rows), 2*mode, 21)
    cars[..., 0] = -3000.*side
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    cars[..., 13] = 45.
    cars[..., 14] = 1.
    for player, at in ((sender, SEND), (receiver, RECEIVE)):
        cars[:, player, 0] = ball[at, 0]
        cars[:, player, 1] = ball[at, 1]+(40.*(tick-at)-110.)*side
        cars[:, player, 4] = side*1200.
    return rows, cars


def assess(rows, portions=(slice(None),), unknown=None):
    actions, _, original = targets(rows)
    if unknown is not None:
        actions[unknown] = torch.nan
    before = actions.clone()
    changes = torch.zeros_like(actions[..., 0])
    counters = dict(passes=0, frames=0)
    for portion in portions:
        decisions = original.clone()
        emphasize(rows, actions, decisions, portion, counters)
        changes[portion] = (decisions[..., PRIORITY]-original[..., PRIORITY])[portion]
        decisions[..., PRIORITY] = original[..., PRIORITY]
        torch.testing.assert_close(decisions, original, equal_nan=True)
        torch.testing.assert_close(before, actions, equal_nan=True)
    return counters, changes


class TeamReplayTests(TestCase):
    def test_training_only_never_leaks_future_controls_to_the_driver(self):
        frames = sequence()[0].numpy()
        counts = dict(passes=0, frames=0)
        plain, = batches(frames, "cpu", large=True)
        training, = batches(frames, "cpu", large=True, passes=counts)
        self.assertEqual(counts["passes"], 1)
        changed = training.play[:, PRIORITY]-plain.play[:, PRIORITY]
        self.assertEqual(int(changed.gt(0).sum()), counts["frames"])
        frozen = counts.copy()
        validation, = batches(frames, "cpu", large=True, validation=True, passes=counts)
        self.assertEqual(counts, frozen)
        for sample in (training, validation):
            for key in ("x", "history", "actions"):
                torch.testing.assert_close(getattr(sample, key), getattr(plain, key), equal_nan=True)

    def test_approaches_on_both_sides_and_rosters(self):
        for mode, sender, receiver in ((2, 0, 1), (2, 3, 2), (3, 2, 0), (3, 4, 5)):
            with self.subTest(mode=mode, sender=sender, receiver=receiver):
                rows, _ = sequence(mode, sender, receiver)
                counters, changes = assess(rows)
                self.assertEqual(counters["passes"], 1)
                self.assertEqual(counters["frames"], int(changes.gt(0.).sum()))
                self.assertTrue((changes[SEND-20:SEND, sender] > 1.49).all())
                self.assertTrue((changes[RECEIVE-20:RECEIVE, receiver] > 1.49).all())
                self.assertFalse(changes[:SEND-21].any())
                self.assertFalse(changes[SEND:, sender].any())
                self.assertFalse(changes[RECEIVE:].any())
                self.assertFalse(changes[:, [i for i in range(2*mode) if i not in (sender, receiver)]].any())
                self.assertLessEqual(changes.max(), 1.50001)

    def test_overlap_and_missing_commands(self):
        rows, _ = sequence()
        counts, change = assess(rows)
        portions = (slice(0, SEND), slice(SEND, SEND+1), slice(SEND+1, RECEIVE), slice(RECEIVE, None))
        split, observed = assess(rows, portions)
        self.assertEqual(split, counts)
        torch.testing.assert_close(observed, change)
        self.assertEqual(assess(rows, portions[:1])[0]["passes"], 0)
        self.assertEqual(assess(rows, portions[1:2])[0]["passes"], 1)
        missing, masked = assess(rows, unknown=(SEND-1, 0))
        self.assertEqual(missing["frames"], counts["frames"]-1)
        self.assertEqual(masked[SEND-1, 0], 0.)

    def test_reject_ambiguous_unproductive_and_interrupted_flights(self):
        for reason in ("rival", "duel", "repeat", "contest", "stationary", "passive", "blocked",
                       "rebound", "backward", "weak", "cut", "kickoff", "score", "gap", "after",
                       "truncated", "late_intervention"):
            with self.subTest(reason=reason):
                rows, cars = sequence(1 if reason == "duel" else 2,
                                      receiver=2 if reason == "rival" else 1,
                                      speed={"weak": 1150., "backward": -1700.}.get(reason, 2200.))
                if reason == "repeat":
                    cars[RECEIVE-8:, 0] = cars[RECEIVE-8:, 1]
                    cars[RECEIVE-8:, 1, 0] = -3000.
                elif reason == "contest":
                    cars[RECEIVE, 2, :3] = rows[RECEIVE, 7:10]
                elif reason in ("stationary", "passive"):
                    who, at = (0, SEND) if reason == "stationary" else (1, RECEIVE)
                    cars[:, who, :3] = cars[at, who, :3].clone()
                    cars[:, who, 4] = 0.
                elif reason in ("blocked", "rebound", "late_intervention"):
                    at = RECEIVE+3 if reason == "late_intervention" else SEND+9
                    rows[at, 11] *= -1
                    if reason != "rebound":
                        cars[at, 3, :3] = rows[at, 7:10]
                elif reason == "cut":
                    rows[SEND+5:, 2] = 1.
                elif reason == "kickoff":
                    rows[:, 6] = 1.
                elif reason == "score":
                    rows[RECEIVE+3:, 4] = 1.
                elif reason in ("gap", "after"):
                    rows[RECEIVE+3 if reason == "after" else SEND+6:, 0] += .1
                elif reason == "truncated":
                    rows = rows[:RECEIVE+6]
                counts, changes = assess(rows)
                self.assertEqual(counts, dict(passes=0, frames=0))
                self.assertFalse(changes.any())
