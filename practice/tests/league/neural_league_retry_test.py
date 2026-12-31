"""One-step button sensitivity on aligned native replay observations."""
from unittest import TestCase

import torch

import league_imitation as imitation
from league_intent import WIDTH
from league_large_accuracy import LargeAccuracy, Validation
from match_freedom import INPUTS


RECENT = imitation.BASE_WIDTH + imitation.V3_WIDTH


def packets(n=6):
    x = torch.zeros(n, INPUTS)
    y = torch.zeros(n, 8)
    history = torch.arange(n).view(-1, 1).float()
    return Validation(x, history, y, torch.zeros_like(y), torch.zeros(n, WIDTH), 2)


def press(data, i, button):
    j = i + data.seats
    data.actions[[i, j], 5+button] = 1.
    data.previous[j, 5+button] = 1.
    data.x[j, -12+button] = 1.
    data.x[j, RECENT+5+button] = 1.
    if button == 0:
        data.x[j, RECENT+11] = 2/15


class Copy:
    plan = True

    def __init__(self):
        self.calls = []

    def __call__(self, x, history, *, planning):
        assert planning and not torch.is_grad_enabled()
        self.calls.append((x.clone(), history.clone()))
        raw = x.new_zeros(len(x), 14)
        raw[:, 10:13] = x[:, -12:-9] + x[:, :3] - .5
        return raw, None, x.new_zeros(len(x), WIDTH)


class Retry(TestCase):
    def measure(self, data, old=()):
        self.policy = Copy()
        accuracy = LargeAccuracy(old)
        self.counters = accuracy.measure(self.policy, data, torch.zeros(3)).tolist()
        accuracy.rows.append(self.counters)
        return accuracy.result()["planning"]

    def test_coincident_onsets_change_just_one_button_and_track_release_duration(self):
        data = packets()
        for key in range(3):
            press(data, 0, key)
        data.x[0, RECENT+11] = -.4
        data.x[2, 1] = 1.  # Boost can also be initiated from the observed state.
        original = tuple(t.clone() for t in data[:-1])
        timing = self.measure(data)["timing"]
        self.assertEqual(len(self.policy.calls), 2)
        factual, _ = self.policy.calls[0]
        retry, history = self.policy.calls[1]
        self.assertEqual(history.tolist(), [[2.], [2.], [2.]])
        expected = factual[2:3].repeat(3, 1)
        for k, button in enumerate(("jump", "boost", "handbrake")):
            expected[k, k-12] = 0.
            expected[k, RECENT+5+k] = -1.
            self.assertEqual(timing[button], dict(presses=1, matched=0, predicted=0, late=1,
                retry=dict(trials=1, withPlayer=1, withNorm=int(k == 1))))
        expected[0, RECENT+11] = -.4-2/15
        torch.testing.assert_close(retry, expected)
        for actual, saved in zip(data[:-1], original):
            torch.testing.assert_close(actual, saved, equal_nan=True)

    def test_midpoint_preserves_main_history_and_compares_even_when_both_miss(self):
        data = packets()
        press(data, 1, 0)
        data.x[3, 0] = -1.
        data.x[3, 193] = 1.
        data.x[3, RECENT+5] = -1.
        data.x[3, RECENT+11] = -.9
        jump = self.measure(data)["timing"]["jump"]
        self.assertEqual(jump["late"], 0)
        self.assertEqual(jump["retry"], dict(trials=1, withPlayer=0, withNorm=0))
        expected = self.policy.calls[0][0][3:4].clone()
        expected[0, -12] = 0.
        torch.testing.assert_close(self.policy.calls[1][0], expected)

    def test_tolerant_start_counts_exact_early_or_independent_recovery_only_once(self):
        data = packets(30)
        for i in (2, 8, 14, 20, 26):
            press(data, i, 1)
        data.x[[0, 2], 1] = 1.  # Exact wins over early.
        data.x[[6, 10], 1] = 1.  # Early wins over a successful retry.
        data.x[16, 1] = 1.  # Next frame stays on after the replay press is removed.
        data.x[19, 1] = 1.  # Another car cannot supply an early press.
        data.x[24, 1] = 1.
        data.previous[24, 6] = torch.nan  # No proof of a start across a cut.
        result = self.measure(data)
        expected = dict(presses=5, exact=1, early=1, after=1)
        self.assertEqual(result["window"]["boost"], expected)
        self.assertEqual(result["timing"]["boost"]["retry"]["withNorm"], 2)
        # A legacy row contributes no invented numerator or denominator.
        older = self.counters[:LargeAccuracy.timed]
        self.assertEqual(self.measure(data, [older])["window"]["boost"], expected)

    def test_no_scoring_missing_prior_unobserved_press_cut_release_or_already_matched(self):
        data = packets(32)
        for i in range(0, 28, 4):
            press(data, i, 1)
        data.previous[0, 6] = torch.nan
        data.previous[6, 6] = torch.nan
        data.x[10, -11] = 0.
        data.x[14, RECENT+6] = 0.
        data.actions[18, 6] = 0.
        data.actions[22, 6] = torch.nan
        data.x[24, 1] = 1.
        boost = self.measure(data)["timing"]["boost"]
        self.assertEqual(boost["matched"], 1)
        self.assertEqual(boost["late"], 1)
        self.assertNotIn("retry", boost)
        self.assertEqual(len(self.policy.calls), 1)

    def test_bounded_policy_batches_chunk_edges_and_old_checkpoint_counters(self):
        data = packets(2052)
        press(data, 2047, 2)
        def select(a, b):
            return Validation(*(v[a:b] for v in data[:-1]), data.seats)
        # Overlap in observations must never add a pair outside the chunk.
        for a, b in ((0, 2048), (2048, None)):
            self.assertNotIn("retry", self.measure(select(a, b))["timing"]["handbrake"])
            self.assertEqual(len(self.policy.calls), 1)
        result = self.measure(data)
        self.assertEqual([len(x) for x, _ in self.policy.calls], [2048, 4, 1])
        self.assertEqual(self.policy.calls[-1][1].item(), 2049.)
        old = self.counters[:LargeAccuracy.timed]
        saved = LargeAccuracy([old]).result()["planning"]
        self.assertNotIn("retry", saved["timing"]["handbrake"])
        self.assertEqual(saved["horizons"], result["horizons"])
        mixed = self.measure(data, [old, self.counters])
        self.assertEqual(mixed["games"], 3)
        self.assertEqual(mixed["timing"]["handbrake"], dict(presses=3, matched=0, predicted=0, late=3,
            retry=dict(trials=2, withPlayer=2, withNorm=0)))
