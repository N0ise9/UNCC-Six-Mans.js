"""Useful replay aerials change imitation weights, never the evidence itself."""
from collections import Counter
import unittest

import torch

from league_aerial_replay import emphasize
from league_design_lessons import batches
from league_design_targets import targets
from league_play_targets import PRIORITY


LAUNCH, HIT = 21, 55


def aerial(*, actor=0, height=740., speed=1450.):
    """Two teams recorded at 30 Hz. One rising car redirects a high ball."""
    rows = torch.zeros(112, 16+4*21)
    tick = torch.arange(len(rows))
    rows[:, 0] = tick/30.
    rows[:, 1] = 2.
    rows[:, 3] = 220.-rows[:, 0]
    direction = 1 if actor < 2 else -1
    rows[:, 9] = height
    rows[:, 11] = torch.where(tick < HIT, 100., speed)*direction
    rows[:, 8] = (tick-HIT)*rows[:, 11]/30.
    cars = rows[:, 16:].view(len(rows), 4, 21)
    cars[..., 0] = torch.tensor([-3200., -2300., 2300., 3200.])
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    cars[..., 13] = 40.
    car = cars[:, actor]
    car[:, 0] = 0.
    car[:, 1] = (41.*(tick-HIT)-80.)*direction
    car[:, 2] = (17.+18.*(tick-18).clamp_min(0)).clamp_max(height-65.)
    car[:, 4] = 1230.*direction
    car[:, 5] = torch.diff(car[:, 2], prepend=car[:1, 2])*30.
    car[18:23, 16] = 1.
    return rows, cars


def measure(rows, portions=(slice(None),)):
    actions, _, original = targets(rows)
    counts = Counter()
    change = torch.zeros_like(actions[..., 0])
    for portion in portions:
        decisions = original.clone()
        emphasize(rows, actions, decisions, portion, counts)
        change[portion] = decisions[portion, :, PRIORITY]-original[portion, :, PRIORITY]
        decisions[..., PRIORITY] = original[..., PRIORITY]
        torch.testing.assert_close(decisions, original, equal_nan=True)
    return counts, change


class AerialReplayTests(unittest.TestCase):
    def test_both_teams_only_actual_takeoff_and_before_hit_receive_extra_weight(self):
        for actor in (0, 3):
            for height in (450., 740.):
                with self.subTest(actor=actor, height=height):
                    rows, _ = aerial(actor=actor, height=height)
                    counts, change = measure(rows)
                    high = int(height >= 700.)
                    self.assertEqual(counts, dict(launches=1, high=high, frames=HIT-5))
                    self.assertTrue((change[5:HIT, actor] > 0.).all())
                    self.assertFalse(change[HIT:].any())
                    self.assertFalse(change[:, [j for j in range(4) if j != actor]].any())
                    if high:
                        low = measure(aerial(actor=actor, height=450.)[0])[1]
                        self.assertTrue((change[5:HIT, actor] > low[5:HIT, actor]).all())

    def test_overlap_counts_each_launch_and_weighted_frame_once(self):
        rows, _ = aerial()
        counts, change = measure(rows)
        portions = (slice(0, LAUNCH), slice(LAUNCH, LAUNCH+1), slice(LAUNCH+1, 44), slice(44, None))
        split, weighted = measure(rows, portions)
        self.assertEqual(counts, split)
        torch.testing.assert_close(weighted, change)
        self.assertEqual(measure(rows, (portions[0],))[0]["launches"], 0)
        self.assertEqual(measure(rows, (portions[1],))[0]["launches"], 1)

    def test_teammate_control_only_counts_across_a_continuous_flight(self):
        # The weak first touch alone does not advance the ball enough. A
        # teammate reaching it after half a second can confirm possession.
        for receiver, interrupted in ((1, False), (3, False), (1, True)):
            with self.subTest(receiver=receiver, interrupted=interrupted):
                rows, cars = aerial(speed=360.)
                second = HIT+15
                rows[second:, 11] = 1300.
                rows[second:, 8] = rows[second, 8]+1300.*torch.arange(len(rows)-second)/30.
                cars[second, receiver, :3] = rows[second, 7:10]
                if interrupted:
                    rows[HIT+12:, 0] += .1
                counts, _ = measure(rows)
                self.assertEqual(counts["launches"], int(receiver == 1 and not interrupted))

    def test_no_accidental_credit_for_low_weak_backward_or_interrupted_flights(self):
        for reason in ("low", "weak", "backward", "contest", "other", "coast", "land",
                       "gap", "scene", "kickoff", "score", "after_gap", "after_score"):
            with self.subTest(reason=reason):
                rows, cars = aerial(height=380. if reason == "low" else 740.,
                                    speed={"weak": 360., "backward": -850.}.get(reason, 1450.))
                if reason == "contest":
                    cars[HIT, 2, :3] = rows[HIT, 7:10]
                elif reason == "other":
                    cars[HIT, 1, :3] = cars[HIT, 0, :3]
                    cars[HIT, 0, 0] = 500.
                elif reason == "coast":
                    cars[:, 0, 16] = 0.
                elif reason == "land":
                    cars[37, 0, 2] = 17.
                elif reason in ("gap", "after_gap"):
                    rows[HIT+3 if reason == "after_gap" else 41:, 0] += .10
                elif reason in ("score", "after_score"):
                    rows[HIT+3 if reason == "after_score" else 41:, 4] = 1.
                elif reason == "scene":
                    rows[41:, 2] = 1.
                elif reason == "kickoff":
                    rows[:, 6] = 1.
                counts, change = measure(rows)
                self.assertFalse(change.any())
                self.assertFalse(sum(counts.values()))

    def test_training_and_validation_keep_identical_observations_and_commands(self):
        frames = aerial()[0].numpy()
        counts = Counter()
        plain, = batches(frames, "cpu", large=True)
        training, = batches(frames, "cpu", large=True, aerials=counts)
        self.assertEqual(counts["launches"], 1)
        self.assertTrue((training.play[:, PRIORITY] > plain.play[:, PRIORITY]).any())
        seen = counts.copy()
        validation, = batches(frames, "cpu", large=True, validation=True, aerials=counts)
        self.assertEqual(counts, seen)
        for sample in (training, validation):
            for name in ("x", "history", "actions"):
                torch.testing.assert_close(getattr(plain, name), getattr(sample, name), equal_nan=True)
