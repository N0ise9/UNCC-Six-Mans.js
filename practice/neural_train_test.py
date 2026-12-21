"""Exercise the learning and promotion paths without touching any deployed controller."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from neural_evaluation import DRILLS, GAMES, LEGACY_GAMES, _finish
from neural_features import INPUTS, labels
from neural_live import driver_path, load_approved, logits
from neural_model import Agent, imitation_loss, log_probs, save_tensors
from neural_ppo import Rollout, advantages, combine, intent_accuracy, learn, replay_loss
from neural_rollouts import partition, worker_limit
from neural_train import TRAINING_REVISION, Trainer, export_champion, export_exhibition, training_workers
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
        self.assertEqual([a.size for a in trainer.rollouts.local.arenas], [1, 2, 3])
        self.assertFalse(torch.equal(original, trainer.agent.actor.weight))
        self.assertEqual(trainer.counts["steps"], 72)
        self.assertEqual(trainer.counts["calibration_updates"], 180)
        status = json.loads((self.root / "status.json").read_bytes())
        self.assertEqual((status["trainingRevision"], status["revisionStart"]), (TRAINING_REVISION, 1))
        self.assertEqual([row["size"] for row in status["quality"]["plays"]], [1, 2, 3])
        self.assertEqual(len(status["drills"]), 76)
        self.assertGreater(trainer.counts["updates"], 0)
        self.assertTrue((self.root / "candidate.pt").exists())
        self.assertFalse(driver_path(self.root / "approved.npz").exists())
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
        self.assertEqual(resumed.counts["calibration_updates"], 180)

    def test_persistent_workers_resume_and_keep_one_optimizer(self):
        trainer = Trainer(self.home, "cpu", lambda: False, fields=6, horizon=10, workers=2)
        self.addCleanup(trainer.rollouts.close)
        trainer.generation()
        child = trainer.rollouts.children[0][0]
        self.assertTrue(child.is_alive())
        trainer.generation()
        self.assertIs(child, trainer.rollouts.children[0][0])
        self.assertEqual(trainer.counts["steps"], 120)
        self.assertEqual(trainer.counts["generation"], 2)
        self.assertEqual(trainer.counts["updates"], int(next(iter(trainer.optimizer.state.values()))["step"]))
        timing = json.loads((self.root / "status.json").read_bytes())["timing"]
        self.assertEqual(timing["workers"], 2)
        self.assertGreaterEqual(timing["totalMs"] + .01, timing["rolloutMs"] + timing["updateMs"])
        # No partial optimizer step or checkpoint on a failed shard.
        saved = trainer.checkpoint.read_bytes()
        child.terminate()
        child.join(5)
        with self.assertRaises((OSError, EOFError, RuntimeError)):
            trainer.generation()
        self.assertEqual(trainer.checkpoint.read_bytes(), saved)

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_owner_prepares_searches_during_remote_rollouts(self):
        trainer = Trainer(self.home, "cuda", lambda: False, fields=6, horizon=12, workers=2)
        self.addCleanup(trainer.rollouts.close)
        trainer.counts["calibrated"] = 2
        trainer.seeded = True
        self.assertIsNone(trainer.rollouts.local)
        with patch.object(trainer, "prepare_searches", wraps=trainer.prepare_searches) as prepare:
            trainer.generation()
            started = perf_counter()
            trainer.generation()
            self.assertEqual(prepare.call_count, 2)
        self.assertLessEqual(started, trainer.rollouts.finished_at)
        self.assertLessEqual(trainer.rollouts.finished_at, perf_counter())
        self.assertGreaterEqual(trainer.timing["searchWaitMs"], 0.)
        self.assertLessEqual(trainer.timing["searchWaitMs"], trainer.timing["rolloutMs"])
        self.assertEqual(len(trainer.rollouts.children), 2)
        self.assertTrue(all(p.is_alive() for p, _ in trainer.rollouts.children))
        self.assertEqual(trainer.counts["steps"], 144)
        self.assertGreater(trainer.counts["updates"], 0)
        self.assertTrue(trainer.search_enabled)
        if trainer.practice is not None:  # Optional below 2 GiB of free VRAM.
            self.assertGreater(trainer.counts["searches"], 0)
        self.assertEqual(trainer.counts["updates"], int(next(iter(trainer.optimizer.state.values()))["step"]))
        self.assertTrue(all(torch.isfinite(p).all() for p in trainer.agent.parameters()))

    def test_twelve_worker_preference_respects_device_headroom_and_manual_override(self):
        self.root.mkdir()
        path = self.root / "workers.txt"
        with patch("neural_rollouts.psutil.cpu_count", return_value=8), \
                patch("neural_rollouts.psutil.WINDOWS", True), \
                patch("neural_rollouts.psutil.Process") as process, \
                patch("neural_rollouts.psutil.virtual_memory") as memory:
            process.return_value.cpu_affinity.return_value = list(range(16))
            memory.return_value.available = 25 << 30
            self.assertEqual(training_workers(self.home, "cuda"), 6)
            for text in ["auto", "13", "-12", "invalid"]:
                path.write_text(text, encoding="utf8")
                self.assertEqual(training_workers(self.home, "cuda"), 6)
            path.write_text("12\n", encoding="utf-8-sig")
            self.assertEqual(training_workers(self.home, "cuda"), 12)
            self.assertEqual(training_workers(self.home, "cuda", 8), 8)
            self.assertEqual(training_workers(self.home, "cpu"), 1)
            process.return_value.cpu_affinity.return_value = list(range(13))
            self.assertEqual(training_workers(self.home, "cuda"), 9)
            memory.return_value.available = 18 << 30
            self.assertEqual(training_workers(self.home, "cuda"), 6)
            self.assertEqual(partition(12, 12), [[3]]*4 + [[2]]*4 + [[1]]*4)

    def test_balances_cars_and_bounds_memory_and_parallelism(self):
        self.assertEqual(partition(12, 4), [[1, 2, 3]] * 4)
        self.assertEqual(partition(3, 1), [[1, 2, 3]])
        for n in (2, 3, 4):
            groups = partition(12, n)
            self.assertEqual(sorted(sum(groups, [])), [1]*4 + [2]*4 + [3]*4)
            self.assertEqual(len(set(map(sum, groups))), 1)
        with patch("neural_rollouts.psutil.cpu_count", return_value=16) as cores, \
                patch("neural_rollouts.psutil.WINDOWS", True), \
                patch("neural_rollouts.psutil.Process") as process, \
                patch("neural_rollouts.psutil.virtual_memory") as memory:
            process.return_value.cpu_affinity.return_value = list(range(16))
            memory.return_value.available = 32 << 30
            self.assertEqual(worker_limit("cuda"), 6)
            self.assertEqual(worker_limit("cpu"), 1)
            cores.return_value = 8
            self.assertEqual(worker_limit("cuda"), 6)
            memory.return_value.available = 17 << 30
            self.assertEqual(worker_limit("cuda"), 4)
            memory.return_value.available = 24 << 30
            cores.return_value = 6
            self.assertEqual(worker_limit("cuda"), 3)
            cores.return_value = 8
            process.return_value.cpu_affinity.return_value = [0, 1, 2]
            self.assertEqual(worker_limit("cuda"), 2)
            memory.return_value.available = 2 << 30
            self.assertEqual(worker_limit("cuda"), 1)

    def test_advantages_are_normalized_across_all_fields_in_time_order(self):
        def batch(values):
            v = np.array(values, dtype=np.float32)
            return Rollout(v[:, None], v[:, None], v, v, v, v[:, None])

        joined = combine([batch([0, 1, 3, 4]), batch([2, 5])], 2)
        order = np.arange(6)
        np.testing.assert_array_equal(joined.states[:, 0], order)
        np.testing.assert_array_equal(joined.returns, order)
        np.testing.assert_allclose(joined.advantage, (order - order.mean()) / order.std(), atol=1e-6)

    def test_batched_supervision_matches_separate_forwards_and_counts_only_used_rows(self):
        from random import Random
        from unittest.mock import Mock
        agent = Agent()
        x, replay = torch.randn(5, INPUTS), torch.randn(128, INPUTS)
        actions = torch.zeros(5, 8, dtype=torch.int64)
        targets = torch.zeros(128, 8, dtype=torch.int64)
        future = torch.cat((torch.randn(128, 9), torch.randint(-1, 3, (128, 5)).float()), dim=1)
        with torch.no_grad():
            logits, values, forecasts = agent(torch.cat([x, replay]))
            policy, state, _ = agent(x)
            expert, _, prediction = agent(replay)
            torch.testing.assert_close(logits[:5], policy)
            torch.testing.assert_close(values[:5], state)
            torch.testing.assert_close(replay_loss(logits[5:], targets, forecasts[5:], future),
                                       replay_loss(expert, targets, prediction, future))
            logp, _ = log_probs(policy, actions)
        data = Mock()
        data.sample.return_value = tuple(v.repeat(4, 1).numpy() for v in (replay, targets, future))
        rollout = Rollout(x.numpy(), actions.numpy(), logp.numpy(), state.numpy(), np.ones(5, np.float32),
                          actions.numpy())
        updates, used = learn(agent, torch.optim.Adam(agent.parameters(), lr=0.), rollout,
                              data, Random(), 10, "cpu", lambda: None, minibatch=3, epochs=2)
        data.sample.assert_called_once()
        self.assertEqual((updates, used), (4, 512))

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

    def test_other_car_supervision_masks_missing_labels_and_has_independent_metrics(self):
        from unittest.mock import Mock
        labels = torch.full((1, 8), -1, dtype=torch.long)
        future = torch.zeros(1, 14)
        future[0, 9:] = torch.tensor([0, -1, 2, 1, -1])
        logits = torch.zeros(1, 8, 3)
        forecast = torch.zeros(1, 24, requires_grad=True)
        replay_loss(logits, labels, forecast, future).backward()
        self.assertEqual(forecast.grad[:, 9:].reshape(5, 3).abs().sum(-1).gt(0).tolist(),
                         [True, False, True, True, False])
        data = Mock()
        x = np.zeros((1, INPUTS), np.float32)
        x[0, 9] = .5
        x[0, 41] = .6
        x[0, 79] = -.6
        data.intent_check.return_value = x, future.numpy()
        agent = Mock(return_value=(None, None, forecast.detach()))
        self.assertEqual(intent_accuracy(agent, data, "cpu"),
                         {"teammates": dict(samples=1, correct=1, baseline=1),
                          "opponents": dict(samples=2, correct=0, baseline=2)})

    def test_exhibition_export_is_separate_and_preserves_existing_calibration(self):
        model = Agent()
        optimizer = torch.optim.Adam(model.parameters())
        counts = {"generation": 25, "calibrated": 2, "revision": 2, "revision_start": 1}
        save_tensors(self.root / "training.pt", {"generation": 25, "agent": model.state_dict(),
                                                 "counts": counts, "optimizer": optimizer.state_dict()})
        trainer = Trainer(self.home, "cpu", lambda: False, fields=3, horizon=8)
        self.addCleanup(trainer.rollouts.close)
        trainer.save()
        self.assertEqual(load_approved(driver_path(self.root / "exhibition.npz"))[0], 25)
        self.assertEqual(export_exhibition(self.root), 25)
        flag = self.root / "exhibition.disabled"
        flag.touch()
        trainer.counts["generation"] = 50
        trainer.save()
        self.assertEqual(load_approved(driver_path(self.root / "exhibition.npz"))[0], 25)
        flag.unlink()
        trainer.save()
        self.assertEqual(load_approved(driver_path(self.root / "exhibition.npz"))[0], 50)
        self.assertFalse(driver_path(self.root / "approved.npz").exists())
        self.assertFalse((self.root / "champion.pt").exists())
        trainer.generation()
        self.assertEqual(trainer.counts["revision_start"], 26)
        self.assertEqual(trainer.counts["calibration_updates"], 0)

    def test_export_from_live_cuda_tensors_and_unavailable_destination(self):
        trainer = Trainer(self.home, "cuda" if torch.cuda.is_available() else "cpu",
                          lambda: False, fields=3, horizon=8)
        self.addCleanup(trainer.rollouts.close)
        trainer.counts["generation"] = 25
        trainer.save()
        path = driver_path(self.root / "exhibition.npz")
        generation, weights = load_approved(path)
        self.assertEqual(generation, 25)
        for name, tensor in trainer.agent.state_dict().items():
            np.testing.assert_array_equal(tensor.detach().cpu().numpy(), weights[name])
        trainer.counts["generation"] = 50
        with patch("neural_train.export_driver", side_effect=OSError("busy")):
            trainer.save()
        self.assertEqual(load_approved(path)[0], 25)
        self.assertTrue((self.root / "opponents" / "2.pt").exists())

    def test_partial_export_bound_to_approved_mode_and_intact_archive(self):
        trainer = Trainer(self.home, "cpu", lambda: False, fields=3, horizon=8)
        self.addCleanup(trainer.rollouts.close)
        candidate = {"agent": Agent().state_dict(), "generation": 42}
        state = {"version": 2, "generation": 42, "incumbent": None, "incumbents": {},
                 "skills": [True] * len(DRILLS),
                 "games": [[int(new and size == 2), 0] for size, _, _, new, _ in GAMES]}
        _finish(self.root, state, candidate, lambda: False)
        receipt = self.root / "champions" / "42.json"
        good = json.loads(receipt.read_bytes())
        for change in ({"championSha256": "bad"}, {"approvedModes": [1, 2]}, {"completed": 192}, {"skillTrials": 1}):
            save_snapshot(receipt, good | change)
            trainer.publish_modes()
            self.assertEqual(trainer.approved_modes, {})
        save_snapshot(receipt, good)
        trainer.publish_modes()
        self.assertEqual(trainer.approved_modes, {"2": 42})
        self.assertEqual(load_approved(driver_path(self.root / "approved-2.npz"))[0], 42)
        self.assertFalse(driver_path(self.root / "approved-1.npz").exists())
        self.assertFalse(driver_path(self.root / "approved.npz").exists())

    def test_export_requires_intact_approved_results_for_each_mode_and_identical_weights(self):
        agent = Agent().eval()
        candidate = {"agent": agent.state_dict(), "generation": 42}
        state = {"version": 1, "generation": 42, "incumbent": None, "skills": [True] * len(DRILLS),
                 "games": [[int(new), 0] for _, _, _, new, _ in LEGACY_GAMES]}
        _finish(self.root, state, candidate, lambda: False)
        receipt = self.root / "champions" / "42.json"
        good = json.loads(receipt.read_bytes())
        export = driver_path(self.root / "approved.npz")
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
