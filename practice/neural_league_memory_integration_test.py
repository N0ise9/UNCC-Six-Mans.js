"""Check per-seat timeframe, field boundaries and the replay-to-simulation handoff."""
from unittest import TestCase

import numpy as np
import torch

import league_memory as memory
from league_branches import COPIES
from league_large_play import Handover
from match_freedom import INPUTS
from neural_league_branches_test import source, populate


class Transfer(TestCase):
    def test_handover_clones_only_each_seats_pre_action_history(self):
        for size in (1, 2, 3):
            frames, cars = source(size)
            populate(cars, "air")
            handover = Handover(frames, 42, "cpu", "targeted", "air")
            _, info = handover.prepared
            count = size*2
            # A chunk boundary exactly at the launch belongs to the next chunk.
            cutoff = info.origins[len(info.origins)//2]
            ids = torch.arange(len(frames)*count, dtype=torch.float32)
            for start, stop in ((0, cutoff*count), (cutoff*count, len(ids))):
                h = ids[start:stop, None, None].expand(-1, *memory.SHAPE).clone()
                handover.collect(h, start)
                h.fill_(-1.)
            windows = handover.seats()
            selected = ids.view(-1, count)[list(info.origins)].repeat_interleave(COPIES, 0)
            torch.testing.assert_close(windows, selected.flatten()[:, None, None].expand_as(windows))

    def test_torch_and_lan_agree_and_only_full_time_erases_the_match(self):
        choose = torch.Generator().manual_seed(873)
        x = torch.rand(4, INPUTS, generator=choose)
        facts = memory.features(x)
        np.testing.assert_allclose(memory.features(x.numpy()), facts.numpy(), atol=1e-6)
        old = torch.zeros(4, *memory.SHAPE)
        no = torch.zeros(4, dtype=torch.bool)
        before = memory.advance(old, x, no)
        self.assertTrue(before[:, -1, 31].gt(0).all())
        # Live play, goal, absent through a demolition, and a new game.
        after = memory.advance(before, x, torch.tensor([False, True, True, True]),
                               active=torch.tensor([True, True, False, True]),
                               done=torch.tensor([False, False, False, True]))
        self.assertTrue(after[0, :-1].any())
        self.assertFalse(after[1:, :-1].any())
        self.assertFalse(after[3].any())
        self.assertGreater(after[1, -1, -1], before[1, -1, -1])
        torch.testing.assert_close(after[2, -1], before[2, -1])
        prior = memory.update_memory(before.numpy()[:, 32:], facts.numpy())
        np.testing.assert_allclose(prior[0], after[0, 32:].numpy(), atol=1e-6)
        np.testing.assert_allclose(prior[1, -1], after[1, -1].numpy(), atol=1e-6)
