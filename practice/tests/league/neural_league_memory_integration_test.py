"""Check per-seat timeframe, field boundaries and the replay-to-simulation handoff."""
from unittest import TestCase
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
import torch

import league_memory as memory
import league_design_sim as sim
from league_branches import COPIES
from league_large_play import Handover
from match_freedom import INPUTS
from tests.league.neural_league_branches_test import source, populate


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
            commands = torch.rand(len(ids), 8, generator=torch.Generator().manual_seed(size))
            commands[:, 5:] = commands[:, 5:].round()
            for start, stop in ((0, cutoff*count), (cutoff*count, len(ids))):
                h = ids[start:stop, None, None].expand(-1, *memory.SHAPE).clone()
                x = torch.full((stop-start, INPUTS), -3.)
                x[:, -17:-9] = commands[start:stop]
                handover.collect(h, x, start)
                h.fill_(-1.)
                x.fill_(-1.)
            windows, previous = handover.seats()
            selected = ids.view(-1, count)[list(info.origins)].repeat_interleave(COPIES, 0)
            torch.testing.assert_close(windows, selected.flatten()[:, None, None].expand_as(windows))
            torch.testing.assert_close(previous, commands[selected.long()])

    def test_first_observation_and_control_history_survive_while_spare_fields_reset(self):
        for size in (1, 2, 3):
            n, cars = 3, 2*size
            f = SimpleNamespace(n=n, c=cars, device=torch.device("cpu"), ball=torch.zeros(n, 9),
                                cars=torch.zeros(n, cars, 19), touched=torch.zeros(n, cars),
                                pads=torch.zeros(n, 34), scores=torch.zeros(n, 2), load_device=Mock())
            f.cars[..., 9] = f.cars[..., 14] = f.cars[..., 16] = 1.
            f.cars[..., 2], f.ball[:, 2] = 17., 140.
            f.cars[..., 0] = torch.arange(cars)*300.
            rollout = sim._Rollout(f)
            state, clock = torch.zeros(2, 9+19*cars), torch.zeros(2, 3)
            previous = torch.zeros(2, cars, 8)
            previous[0, 0] = torch.tensor([-.8, .4, 0., 0., 0., 1., 1., 0.])
            previous[1, -1, 7] = 1.
            history = torch.zeros(2*cars, *memory.SHAPE)
            history[1, 31, 31] = 1.
            rollout.load(state, clock, 17, previous, history)
            torch.testing.assert_close(rollout.x[:2, :, -17:-9], previous)
            start = sim.obs.BASE_WIDTH+sim.obs.V3_WIDTH
            recent = rollout.x[..., start:start+12]
            torch.testing.assert_close(recent[0, 0, :5], previous[0, 0, :5])
            torch.testing.assert_close(recent[0, 0, 5:8], torch.tensor([1., 1., -1.]))
            torch.testing.assert_close(recent[0, 1, 5:8], -torch.ones(3))
            self.assertAlmostEqual(float(recent[0, 0, 11]), 2/15)
            self.assertEqual(float(recent[1, -1, 7]), 1.)
            self.assertFalse(recent[-1].any() or rollout.previous[-1].any())
            self.assertFalse(rollout.x[..., 30:32].any())
            rollout.load(state, clock, 18)
            self.assertFalse(rollout.previous.any() or recent.any())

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
