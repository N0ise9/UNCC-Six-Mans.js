"""Exercise the exact approval clocks and controllers without candidate files."""
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from neural_eval_batch import MatchBatch
from neural_model import Agent, NeuralTeam
from neural_play import ScriptedTeam
from neural_trials import play_match


class BatchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.blue = NeuralTeam(Agent().eval())
        self.orange = NeuralTeam(Agent().eval())
        self.script = ScriptedTeam("aggressive")
        self.scene = dict(source="pro", ball=[0, 5050, 93], ballVelocity=[0, 1800, 0], ballSpin=[0, 0, 0],
                          cars=[dict(p=[500, y, 17], v=[0, 0, 0], q=[0, 0, 0, 1], omega=[0, 0, 0], boost=50)
                                for y in (-500, 500)])

    def test_both_sides_score_order_reset_and_short_final_decision(self):
        fixtures = [(1, 72, self.blue, self.script, self.scene),
                    (3, 17, self.orange, self.blue, None),
                    (2, 41, self.script, self.orange, None),
                    (1, 72, self.script, self.blue, self.scene)]
        opts = dict(seconds=49/60, overtime=7/60, stable_pickups=True)
        expected = [play_match(n, seed, blue, orange, scene=scene, **opts)
                    for n, seed, blue, orange, scene in fixtures]
        batch = MatchBatch(False)
        beat = Mock()
        self.assertEqual(batch.play(fixtures, None, beat, **opts), expected)
        self.assertEqual(expected, [(1, 0), (0, 0), (0, 0), (1, 0)])
        self.assertEqual(beat.call_args.args[0]["device"], "cpu")

    def test_independent_memories_and_cpu_retry_without_replaying_tick(self):
        histories = set()
        calls = []
        original = NeuralTeam.prepare
        def record(policy, frames, reset):
            histories.add(policy)
            calls.append(reset)
            return original(policy, frames, reset)
        fixtures = [(3, i, self.blue, self.orange, None) for i in range(12)]
        with patch("neural_eval_batch.EvalCuda") as cuda, patch.object(NeuralTeam, "prepare", record):
            engine = MatchBatch(True)
            cuda.return_value.actions.side_effect = RuntimeError("test CUDA failure")
            result = engine.play(fixtures, None, None, seconds=8/60, overtime=0)
        self.assertEqual(len(histories), 24)
        self.assertEqual(result, [(0, 0)]*12)
        self.assertEqual(calls, [True]*24 + [False]*24)
        cuda.return_value.actions.assert_called_once()
        self.assertEqual(cuda.return_value.actions.call_args.args[1].shape[0], 24)
        self.assertTrue(engine.fallback)
        self.assertFalse(self.blue.history or self.orange.history)

    def test_cancel_during_group_never_returns_partial_score(self):
        beat = Mock()
        batch = MatchBatch(False)
        with self.assertRaises(InterruptedError):
            batch.play([(2, 14, self.blue, self.orange, None)]*2, lambda: beat.called, beat)
        self.assertTrue(beat.called)
