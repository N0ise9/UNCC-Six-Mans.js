"""Exercise the learning and promotion paths without touching any deployed controller."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from neural_evaluation import DRILLS, GAMES, _finish
from neural_features import INPUTS, labels
from neural_live import load_approved, logits
from neural_model import Agent, imitation_loss, save_tensors
from neural_ppo import advantages
from neural_train import Trainer, export_champion
from policy import save_snapshot


class TrainingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.home / "neural"
        self.enterContext(patch("neural_train.frozen_teacher", return_value={
            "live": {}, "prior": {}, "timing": {}, "replays": {},
        }))

    def test_three_modes_update_checkpoint_pause_and_resume(self):
        paused = False

        def start():
            return Trainer(self.home, "cpu", lambda: paused, fields=3, horizon=12)

        trainer = start()
        original = trainer.agent.actor.weight.detach().clone()
        trainer.generation()
        trainer.generation()
        self.assertEqual([a.size for a in trainer.arenas], [1, 2, 3])
        self.assertFalse(torch.equal(original, trainer.agent.actor.weight))
        self.assertEqual(trainer.counts["steps"], 72)
        self.assertGreater(trainer.counts["updates"], 0)
        self.assertTrue((self.root / "candidate.pt").exists())
        self.assertFalse((self.root / "approved.npz").exists())
        paused = True
        saved = trainer.checkpoint.read_bytes()
        with self.assertRaises(InterruptedError):
            trainer.generation()
        self.assertEqual(saved, trainer.checkpoint.read_bytes())
        paused = False
        resumed = start()
        self.assertEqual(resumed.counts, trainer.counts)
        self.assertTrue(torch.equal(resumed.agent.actor.weight, trainer.agent.actor.weight))
        for old, new in zip(trainer.optimizer.state.values(), resumed.optimizer.state.values(), strict=True):
            self.assertTrue(torch.equal(old["exp_avg"], new["exp_avg"]))
        resumed.generation()
        self.assertEqual(resumed.counts["steps"], 108)

    def test_terminal_state_cuts_bootstrap_and_previous_play(self):
        reward = np.array([[1.], [3.], [50.]])
        result = advantages(reward, np.zeros_like(reward), np.array([[0], [1], [0]]),
                            np.array([5.]), gamma=1., decay=1.)
        np.testing.assert_array_equal(result, [[4.], [3.], [55.]])

    def test_unknown_controls_do_not_become_examples(self):
        target = torch.tensor([labels({"steer": -.5, "boost": False})])
        scores = torch.zeros(1, 8, 3, requires_grad=True)
        imitation_loss(scores, target).backward()
        self.assertEqual(torch.count_nonzero(scores.grad[target < 0]), 0)
        self.assertGreater(torch.count_nonzero(scores.grad[target >= 0]), 0)
        self.assertEqual(imitation_loss(scores, torch.full_like(target, -1)).item(), 0.)

    def test_export_requires_intact_approved_results_for_each_mode_and_identical_weights(self):
        agent = Agent().eval()
        candidate = {"agent": agent.state_dict(), "generation": 42}
        state = {"generation": 42, "incumbent": None, "skills": [True] * len(DRILLS),
                 "games": [[int(new), 0] for _, _, _, new, _ in GAMES]}
        _finish(self.root, state, candidate, lambda: False)
        receipt = self.root / "champions" / "42.json"
        good = json.loads(receipt.read_bytes())
        export = self.root / "approved.npz"
        for change in ({"championSha256": "bad"}, {"completed": 1}, {"skillTrials": 0},
                       {"checks": [good["checks"][0]] * 3}, {"passed": False}):
            save_snapshot(receipt, good | change)
            self.assertIsNone(export_champion(self.root))
            self.assertFalse(export.exists())
        save_snapshot(receipt, good)
        self.assertEqual(export_champion(self.root), 42)
        generation, tensors = load_approved(export)
        self.assertEqual(generation, 42)
        x = torch.randn(32, INPUTS)
        expected = agent(x)[0].argmax(-1).numpy()
        actual = np.stack([logits(tensors, row).argmax(-1) for row in x.numpy()])
        np.testing.assert_array_equal(expected, actual)
        saved = export.read_bytes()
        save_tensors(self.root / "champions" / "42.pt", {"agent": Agent().state_dict(), "generation": 42})
        with self.assertRaises(ValueError):
            export_champion(self.root)
        self.assertEqual(saved, export.read_bytes())
