"""Mechanical timing uses causal examples and held-out, seat-local comparisons."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from neural_data import _compile
from tests.neural.neural_data_test import recording
from neural_examples import _timing_windows
from neural_features import INPUTS, V3_WIDTH, WIDTH
from neural_ppo import replay_loss
from neural_quality import _timing, button_counts


class TimingTests(TestCase):
    def test_links_are_seat_local_and_break_at_gaps_and_clip_boundaries(self):
        clip = recording()
        for frame in clip["frames"]:
            for car in frame["cars"]:
                car["controls"] = dict(jump=False)
        clip["frames"][2]["cars"][0]["controls"] = {}
        links = []
        _compile([clip, clip], links=links)
        self.assertEqual(links, [-1, -1, 1, -1, 2, 3, 4, 5, 6,
                                 -1, -1, 10, -1, 11, 12, 13, 14, 15])

    def test_near_match_consumes_one_press_and_never_uses_another_seat(self):
        actual = np.array([0, 1, 1, 0, 0, 0, 1], bool)
        chosen = np.array([1, 0, 0, 0, 1, 0, 1], bool)
        links = np.array([-1, -1, 0, 1, 2, 3, 4])
        self.assertEqual(_timing(actual, chosen, links),
                         dict(starts=3, predictedStarts=3, timed=1, near=2, falseStarts=1))

    def test_rolling_buttons_does_not_reward_copying_the_last_human_action(self):
        clip = recording()
        for i, frame in enumerate(clip["frames"]):
            frame["cars"][0]["controls"] = dict(jump=i in (2, 3), boost=i == 3, handbrake=i == 1)
        links = []
        _, check = _compile([clip], links=links)
        data = SimpleNamespace(_check=check, check_links=np.array(links))
        original = check[0].copy()

        def repeat(x):
            # One-tick lag would "match" all three presses if the driver could
            # copy recorded controls. Also check the older history slice.
            for offset in (0, WIDTH):
                self.assertTrue((x[:, offset + V3_WIDTH + 5:offset + V3_WIDTH + 8] <= 0).all())
                self.assertTrue((x[:, offset + V3_WIDTH + 11] <= 0).all())
            logits = torch.zeros((len(x), 8, 3))
            logits[:, 5:, 1] = x[:, V3_WIDTH + 5:V3_WIDTH + 8]
            return logits

        rows = button_counts(SimpleNamespace(action_logits=repeat), data, "cpu", 25)["rows"]
        for row in rows[:3]:
            self.assertEqual(row["starts"], 1)
            self.assertEqual(row["near"], 0)
            self.assertEqual(row["predictedStarts"], 0)

        # Predict an early jump, exact boost, and late slide. Hold all three.
        ticks = iter(range(1, 6))

        def press(x):
            logits = torch.zeros((len(x), 8, 3))
            logits[:, 5:, 1] = (torch.tensor([1, 3, 2]) <= next(ticks)).float()
            return logits

        rows = button_counts(SimpleNamespace(action_logits=press), data, "cpu", 25)["rows"]
        self.assertEqual([row["timed"] for row in rows[:3]], [0, 1, 0])
        for row in rows[:3]:
            self.assertEqual((row["near"], row["predictedStarts"], row["falseStarts"]), (1, 1, 0))
        np.testing.assert_array_equal(check[0], original)

    def test_only_known_transitions_gain_weight_and_air_roll_is_excluded(self):
        x = torch.zeros((5, INPUTS))
        x[:4, 35] = 1
        x[:, V3_WIDTH + 5:V3_WIDTH + 8] = torch.tensor([-1, 1, 1, 0, -1])[:, None]
        y = torch.zeros((5, 8), dtype=torch.long)
        y[[0, 2, 3, 4], 5:] = 1
        y[4, 6] = -1
        logits = torch.zeros((5, 8, 3), requires_grad=True)
        forecast = torch.zeros((5, 24), requires_grad=True)
        future = torch.zeros((5, 17))
        future[:, 14:16] = torch.tensor([.65, .5])
        old = torch.autograd.grad(replay_loss(logits, y, forecast, future), (logits, forecast))
        new = torch.autograd.grad(replay_loss(logits, y, forecast, future, x), (logits, forecast))
        weights = torch.ones_like(y, dtype=torch.float32)
        weights[:2, 5:] = torch.tensor([2, 1.25, 2])
        weights[4, 5:] = torch.tensor([2, 0, 0])
        torch.testing.assert_close(new[0], old[0] * weights.unsqueeze(-1))
        torch.testing.assert_close(new[1], old[1])

    def test_dodge_timing_comes_only_from_verified_directional_airborne_presses(self):
        x = np.zeros((10, INPUTS), np.float32)
        x[:, 0] = np.arange(10)
        x[:3, 35] = 1
        x[:, 6:8] = 1
        y = np.ones((10, 8), np.int64)
        y[:, 5:] = 0
        y[2:4, 5] = y[6, 5] = 1
        y[6, 2] = 0
        y[4:7, 6] = y[1, 7] = 1
        bank = dict(dodge=[(x, y)])
        jump, dodge, boost, slide = _timing_windows(bank)
        self.assertEqual([len(g) for g in (jump, dodge, boost, slide)], [3, 1, 2, 2])
        np.testing.assert_array_equal(dodge[0][1][:, 5], [0, 0, 1, 0, 0])
        x[6, 6] = 0
        self.assertEqual(len(_timing_windows(bank)), 3)
