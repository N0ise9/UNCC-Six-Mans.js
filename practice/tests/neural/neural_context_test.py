"""Check long memory across the trainer, CPU workers and live seats."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from neural_features import BINS, EVENTS, INPUTS, PLAY, PLAYERS, V5_WIDTH, WIDTH
from tests.neural.neural_history_test import state
from neural_live import NeuralSeat, logits
from neural_model import Agent, NeuralTeam
from neural_rollouts import rollout_actor


class ContextTests(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(381)
        self.model = Agent()
        # Exercise all paths after the zero-output initialization.
        torch.nn.init.normal_(self.model.context.merge.weight, std=.08)
        self.x = torch.randn(7, INPUTS)
        self.x[:, PLAY].view(-1, BINS, EVENTS)[:, :, 0] = 1
        self.x[:, 56:133:19] = 1
        self.x[:, 55:133:19] = 0
        self.x[0, 56:133:19] = 0
        self.x[1, 55:133:19] = 1

    def test_gradients_reach_oldest_bucket_and_player_attention(self):
        x = self.x.requires_grad_()
        self.model.context(x).square().sum().backward()
        grad = x.grad[:, PLAY].reshape(-1, BINS, EVENTS)
        self.assertTrue((grad.abs().sum((0, 2)) > 0).all())
        self.assertTrue((x.grad[2:, PLAYERS].abs().sum(0) > 0).all())
        self.assertEqual(x.grad[:2, PLAYERS].abs().sum().item(), 0)
        for p in self.model.context.parameters():
            self.assertGreater(p.grad.abs().max().item(), 0)

    def test_live_and_traced_rollouts_match_eager_after_learning(self):
        worker = rollout_actor()
        worker.load_state_dict(self.model.state_dict())
        weights = {k: v.numpy() for k, v in self.model.state_dict().items()}
        expected = self.model.action_logits(self.x).detach()
        torch.testing.assert_close(worker.action_logits(self.x), expected)
        actual = np.stack([logits(weights, x) for x in self.x.numpy()])
        np.testing.assert_allclose(actual, expected.numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1).numpy())

    def test_preserve_tendencies_after_goal_and_reset_for_replacement_or_rematch(self):
        weights = {k: v.numpy() for k, v in self.model.state_dict().items()}
        pinned = SimpleNamespace(exhibition=SimpleNamespace(model=None), select=lambda *_: ((4, weights), False))
        seat = NeuralSeat(SimpleNamespace(approved=pinned))
        team = NeuralTeam(self.model)
        roster = ((0, 0), (1, 1), (2, 1))
        for tick in range(20):
            frame = state(tick / 15)
            seat.track_match(roster, frame.time, False)
            self.assertEqual(seat.step(frame), team([frame], tick == 0)[0])
        seat.reset(boundary=True)
        kickoff = replace(state(2.), kickoff=True, scores=(1, 0))
        seat.track_match(roster, 2., False)
        self.assertEqual(seat.step(kickoff), team([kickoff], True)[0])
        row = seat.history[1]
        self.assertFalse(row[PLAY].any())
        self.assertTrue(row[PLAYERS].any())
        np.testing.assert_array_equal(row, team.history[kickoff.me.id][2])
        seat.track_match((*roster[:2], (3, 1)), 3., False)
        self.assertFalse(seat.memory.match.players)
        seat.step(state(3.))
        self.assertFalse(seat.history[1][V5_WIDTH:PLAYERS.stop].any())
        seat.track_match(roster, 4., True)
        self.assertFalse(seat.memory.match.players)
        team([state()], True)
        self.assertFalse(team.history[kickoff.me.id][2][PLAYERS].any())
