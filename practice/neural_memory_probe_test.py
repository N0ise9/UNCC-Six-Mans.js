"""Check memory masking and the perspective of the side-swapped fixtures."""
from unittest import TestCase
from unittest.mock import patch

import torch

from neural_features import INPUTS, V5_WIDTH, V6_WIDTH, WIDTH
from neural_memory_probe import Probe, compare


class MemoryProbeTests(TestCase):
    def test_control_ablation_leaves_short_observations_and_input_intact(self):
        rows = []

        class Agent:
            def action_logits(self, x):
                rows.append(x)
                result = torch.zeros(len(x), 8, 3)
                result[:, 1, 1] = x[:, V5_WIDTH] + x[:, WIDTH + V5_WIDTH]
                return result

        x = torch.ones(3, INPUTS)
        x[0, V5_WIDTH] = x[0, WIDTH + V5_WIDTH] = 0
        original = x.clone()
        full, short = Probe(Agent(), False), Probe(Agent(), True)
        self.assertEqual(full.action_logits(x).argmax(-1)[:, 1].tolist(), [0, 1, 1])
        self.assertEqual(short.action_logits(x).argmax(-1)[:, 1].tolist(), [0, 0, 0])
        self.assertEqual((full.changed, full.decisions), (2, 3))
        torch.testing.assert_close(x, original)
        for masked in (rows[0], rows[2]):
            frames = masked.view(3, 2, WIDTH)
            self.assertTrue((frames[:, :, :V5_WIDTH] == 1).all())
            self.assertFalse(frames[:, :, V5_WIDTH:V6_WIDTH].any())
            self.assertTrue((frames[:, :, V6_WIDTH:] == 1).all())

    def test_paired_score_uses_memory_teams_perspective(self):
        with patch("neural_memory_probe.play_match", side_effect=[(2, 0), (2, 1), (0, 0), (0, 3)]) as play:
            row = compare(object(), 3, 2, 15)
        self.assertEqual(row, dict(games=4, wins=2, losses=1, draws=1,
                                   scored=6, conceded=2, changed=0, decisions=0))
        seeds = []
        for i, call in enumerate(play.call_args_list):
            size, seed, blue, orange = call.args
            seeds.append(seed)
            self.assertEqual(size, 3)
            self.assertEqual(call.kwargs, dict(seconds=15, overtime=0))
            self.assertEqual((blue.agent.masked, orange.agent.masked), (bool(i % 2), not i % 2))
            self.assertIs(blue.agent.agent, orange.agent.agent)
        self.assertEqual(seeds[::2], seeds[1::2])
        self.assertNotEqual(seeds[0], seeds[2])
