"""Compare parallel replay memory to a chronological driver, including cuts."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import league_design_lessons as lessons
from league_memory import MATCH_TICKS, SHAPE, SHORT, features, update_memory
from league_memory_replay import summaries
from league_replay_features import _timing
from match_freedom import INPUTS
from tests.league.neural_league_replay_features_test import game


def timeline(n=2007):
    frames, _ = game(2, n)
    frames[:, 2] = 0
    # A natural goal with a jump over the celebration and kickoff.
    frames[333:, 4] += 1
    frames[333:, 0] += 4.
    frames[333:337, 6] = 1.
    frames[333:, 2] += 1
    # Time discontinuity and unrelated segment cut.
    frames[608:, 0] += .5
    frames[795:, 2] += 1
    return frames


def context(x, frames, first, start, stop, carry=None):
    rows = torch.as_tensor(frames[first:stop+31], device=x.device)
    reset, main = (torch.as_tensor(a, device=x.device) for a in _timing(frames[first:stop+31]))
    owner = torch.searchsorted(main, torch.arange(len(rows), device=x.device), right=True)-1
    scored = slice(start-first, stop-first)
    past, carry = summaries(x[first:first+len(rows)], rows, reset, main, owner, scored, carry)
    return past[scored], carry


class ReplayMemory(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(531)

    def test_exact_ownership_goal_reset_and_discontinuities(self):
        frames = timeline()
        x = torch.randn(len(frames), 4, INPUTS)
        actual, _ = context(x, frames, 0, 0, len(frames))
        reset, main = _timing(frames)
        expected = torch.empty_like(actual)
        state = torch.zeros_like(actual[0])
        for i, j in zip(main, [*main[1:], len(frames)]):
            if reset[i]:
                state[:, :3].zero_()
                if i != 333:
                    state[:, 3].zero_()
            expected[i:j] = state
            state = update_memory(state, features(x[i]))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        self.assertEqual(actual[333, :, :3].count_nonzero(), 0)
        self.assertGreater(actual[333, 0, 3, 31]*MATCH_TICKS, 160)
        self.assertEqual(actual[[608, 795]].count_nonzero(), 0)
        self.assertFalse(torch.equal(actual[-1, 0], actual[-1, 1]))

    def test_segmented_scan_survives_overlap_midpoint_and_overtime(self):
        frames = timeline(10233)
        x = torch.randn(len(frames), 4, INPUTS)
        expected, _ = context(x, frames, 0, 0, len(frames))
        parts, carry = [], None
        for first, start, stop in lessons.spans(frames, 977):
            part, carry = context(x, frames, first, start, stop, carry)
            parts.append(part)
        torch.testing.assert_close(torch.cat(parts), expected, atol=1e-5, rtol=1e-5)
        self.assertGreater(expected[-1, 0, -1, -1], 1.)
        # Even a seam starting on an earlier main's refinement uses that
        # main's pre-update memory, irrespective of fresh prefix observations.
        frozen, carry = context(x, frames, 0, 0, 115)
        x[:115].neg_()
        later, _ = context(x, frames, 0, 115, 290, carry)
        torch.testing.assert_close(later[0], frozen[-1], atol=0., rtol=0.)
        torch.testing.assert_close(later, expected[115:290], atol=1e-5, rtol=1e-5)

    def test_current_or_future_inputs_never_reach_summary(self):
        frames = timeline()
        x = torch.randn(len(frames), 4, INPUTS)
        initial, _ = context(x, frames, 0, 0, len(frames))
        _, main = _timing(frames)
        refinements = np.setdiff1d(np.arange(len(x)), main)
        x[refinements] = -1.
        x[main[27]:] = 1.
        changed, _ = context(x, frames, 0, 0, len(frames))
        end = main[28]
        torch.testing.assert_close(changed[:end], initial[:end], rtol=0., atol=0.)
        self.assertFalse(torch.equal(changed[end], initial[end]))

    def test_training_and_held_out_histories_match_and_keep_short_motion(self):
        frames = timeline(119)
        full = next(lessons.batches(frames, "cpu", large=True))
        self.assertEqual(tuple(full.history.shape[1:]), SHAPE)
        x = full.x.view(len(frames), 4, INPUTS)
        short = lessons.window(x, *_timing(frames), length=SHORT)
        torch.testing.assert_close(full.history[:, :SHORT], short.flatten(0, 1), atol=0., rtol=0.)
        with patch.object(lessons, "spans", return_value=[(0, 0, 53), (0, 53, 119)]):
            parts = list(lessons.batches(frames, "cpu", large=True, validation=True))
        torch.testing.assert_close(torch.cat([p.history for p in parts]), full.history,
                                   atol=1e-6, rtol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_device_scan_matches_cpu_across_seams_and_restarts(self):
        frames = timeline()
        x = torch.randn(len(frames), 4, INPUTS)
        expected, _ = context(x, frames, 0, 0, len(frames))
        device_x = x.cuda()
        parts, carry = [], None
        for first, start, stop in lessons.spans(frames, 391):
            part, carry = context(device_x, frames, first, start, stop, carry)
            parts.append(part)
        torch.testing.assert_close(torch.cat(parts).cpu(), expected, atol=1e-5, rtol=1e-5)
