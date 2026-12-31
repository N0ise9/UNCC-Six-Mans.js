"""Quality labels have no influence on the actor's observations or held-out checks."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from neural_data import _compile
from tests.neural.neural_data_test import recording
from neural_library import compile_record
from neural_ppo import replay_loss
from neural_replay_quality import (CONFIRMED, CORRECTED, IMITATE, INCONCLUSIVE,
                                   PAIR, SOURCE, TRAIN_COLUMNS, UNCHECKED, WASTED_BOOST,
                                   _candidate, _compare, account, metrics, outcome, reconsider)
from tests.neural.neural_team_verify_test import shot


def approach():
    clip = recording()
    for frame in clip["frames"]:
        frame.update(ball=[0, 2540, 93], ballVelocity=[0, 150, 0], ballSpin=[0, 0, 0])
        frame["cars"][0].update(p=[-50, 2250, 17], v=[0, 800, 0], q=[0, 0, .5**.5, .5**.5],
                                omega=[0, 0, 0], boost=65)
        frame["cars"][1].update(p=[3100, 3000, 17], v=[0, -400, 0], q=[0, 0, -.5**.5, .5**.5],
                                omega=[0, 0, 0], boost=32)
    clip["frames"][1]["cars"][0]["controls"] = dict(throttle=1, steer=1, boost=True,
                                                    jump=False, handbrake=False)
    return clip


class ReplayQualityTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_simulated_setback_changes_only_verified_teacher_channels(self):
        row = shot(2, 0, shift=-50)
        row[10], row[23] = 290/5200, 800/2300
        def step():
            return (np.stack([row, row]), np.array([[2, 2, 1, 1, 1, 0, 1, 0]] * 2),
                    np.ones((2, 8, 3)), [.5, -.3], [False, False], [[1] * 8, [1] * 8])
        history = [step() for _ in range(4)]
        before = deepcopy(history)
        stats = Counter()
        reconsider(history, 1, 2, stats, 2)
        self.assertEqual(stats, Counter(cycle_2_setbacks=1, cycle_2_paired=1, cycle_2_corrected=1))
        self.assertEqual(history[1][-1][1], [-1, 0, -1, -1, -1, -1, 0, -1])
        for i, (prior, current) in enumerate(zip(before, history)):
            for a, b in zip(prior[:-1], current[:-1]):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(prior[-1][0], current[-1][0])
            if i != 1:
                self.assertEqual(prior[-1], current[-1])
        with patch("neural_replay_quality._compare", side_effect=AssertionError):
            reconsider(history, 1, 4, stats, 2)
            history[1][-2][1] = True
            reconsider(history, 1, 2, stats, 2)
            history[1] = step()
            history[1][1][1, 5] = 1
            reconsider(history, 1, 2, stats, 2)
        self.assertEqual((stats["cycle_2_setbacks"], stats["cycle_2_paired"]), (4, 1))

    def test_only_a_clear_loss_of_control_is_discounted(self):
        clip = approach()
        scenes = clip["frames"]
        scenes[1]["cars"][0]["p"] = [0, 2380, 17]
        scenes[5].update(ball=[0, 2000, 93], ballVelocity=[0, -300, 0])
        scenes[5]["cars"][0]["p"] = [0, 2700, 17]
        scenes[5]["cars"][1]["p"] = [0, 1800, 17]
        self.assertEqual(outcome(scenes, 1, 0), (.2, False))
        scenes[5]["ballVelocity"] = [0, 3000, 0]
        self.assertEqual(outcome(scenes, 1, 0), (1., True))
        scenes[5].update(ball=[0, -4100, 93], ballVelocity=[0, -1700, 0])
        self.assertEqual(outcome(scenes, 1, 0), (0., False))
        scenes[1]["cars"][1]["p"] = [200, 2540, 17]
        self.assertEqual(outcome(scenes, 1, 0), (1., False))  # A contested touch.
        scenes[1]["cars"][1]["p"] = [3100, 3000, 17]
        for scene in scenes:
            scene["cars"].append(dict(p=[3200, 300, 17]))
        scenes[3]["cars"][2]["p"] = [0, 2540, 17]
        self.assertEqual(outcome(scenes, 1, 0), (1., True))  # Receiver had it first.

    def test_boost_discount_requires_observed_expenditure_and_no_turn(self):
        clip = approach()
        for i, frame in enumerate(clip["frames"]):
            frame["cars"][0].update(v=[0, 2290, 0], boost=64 - 4*i)
        _, (_, labels, future) = _compile([clip], weighted=True)
        self.assertEqual(future[0, PAIR], WASTED_BOOST)
        np.testing.assert_array_equal(labels[0], [2, 2, -1, -1, -1, 0, -1, 0])
        clip["frames"][2]["cars"][0]["omega"][2] = 2.
        _, (_, _, future) = _compile([clip], weighted=True)
        self.assertNotEqual(future[0, PAIR], WASTED_BOOST)

    def test_real_physics_works_in_both_directions_and_all_modes(self):
        for size in (1, 2, 3):
            for color in (0, 1):
                row = shot(size, color, shift=50 if color else -50)
                row[10], row[23] = 290/5200, 800/2300
                state, recorded, proposal = _candidate(row, [2, 2, -1, -1, -1, 0, 1, 0])
                self.assertEqual(_compare(state, recorded, proposal), CORRECTED)
                self.assertEqual(_compare(state, proposal, recorded), CONFIRMED)

    def test_reliable_alternatives_only_for_training_without_future_leakage(self):
        clip = approach()
        original = deepcopy(clip)
        with patch("neural_replay_quality._compare", side_effect=AssertionError):
            held = compile_record(dict(kind="held", clips=[clip]))["data"]
        record = compile_record(dict(kind="train", clips=[clip]))["data"]
        self.assertEqual(clip, original)
        np.testing.assert_array_equal(record[0], held[0])
        np.testing.assert_array_equal(record[2][:, :14], held[2])
        self.assertEqual(record[2][0, PAIR], CORRECTED)
        self.assertEqual(record[2][0, SOURCE], 1.)
        np.testing.assert_array_equal(record[1][0], [-1, 0, -1, -1, -1, -1, 0, -1])
        np.testing.assert_array_equal(held[1][0], [2, 2, -1, -1, -1, 0, 1, 0])
        clip["frames"][3]["ballVelocity"] = [0, 3000, 0]
        _, later = _compile([clip], weighted=True)
        np.testing.assert_array_equal(record[0], later[0])
        self.assertEqual(later[2][0, PAIR], UNCHECKED)
        np.testing.assert_array_equal(later[1], held[1])

    def test_ambiguity_or_missing_buttons_never_teach_a_correction(self):
        clip = approach()
        with patch("neural_replay_quality._verifier") as pitch:
            pitch.return_value._trial.side_effect = [(1, 0., 0.), (0, 0., 0.),
                                                      (0, 0., 0.), (1, 0., 0.)]
            _, (_, y, f) = _compile([clip] * 32, weighted=True)
            self.assertEqual(pitch.return_value._trial.call_count, 4)  # Repeated starts share a cap.
            self.assertEqual((f[:, PAIR] == INCONCLUSIVE).sum(), 1)
            self.assertTrue((y[:, 1] == 2).all())
            del clip["frames"][1]["cars"][0]["controls"]["jump"]
            _, (_, y, f) = _compile([clip], weighted=True)
            self.assertEqual(f[0, PAIR], UNCHECKED)
            self.assertEqual(y[0, 5], -1)

    def test_only_imitation_changes_and_rank_weights_survive(self):
        logits = torch.randn(3, 8, 3, requires_grad=True)
        forecast = torch.randn(3, 24, requires_grad=True)
        targets = torch.zeros(3, 8, dtype=torch.long)
        future = torch.zeros(3, TRAIN_COLUMNS)
        future[:, SOURCE] = torch.tensor([1., .95, .65])
        future[:, IMITATE] = torch.tensor([0., .2, 1.])
        original = torch.autograd.grad(replay_loss(logits, targets, forecast, future[:, :15]),
                                       (logits, forecast))
        tuned = torch.autograd.grad(replay_loss(logits, targets, forecast, future), (logits, forecast))
        torch.testing.assert_close(tuned[0], original[0] * future[:, IMITATE, None, None])
        torch.testing.assert_close(tuned[1], original[1])
        self.assertGreater(tuned[1][0].abs().sum().item(), 0.)

    def test_accounting_stops_at_committed_rows(self):
        counts = Counter()
        future = np.ones((6, TRAIN_COLUMNS), np.float32)
        future[:, PAIR] = [WASTED_BOOST, CONFIRMED, INCONCLUSIVE, CORRECTED, UNCHECKED, CORRECTED]
        future[4, IMITATE] = 0.
        account(counts, future, 5)
        self.assertEqual(metrics(counts), dict(rows=5, downweighted=2, pairs=3,
                                               confirmed=1, corrected=1))
