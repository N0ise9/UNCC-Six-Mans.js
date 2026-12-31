import json
import multiprocessing
from pathlib import Path
from random import Random
from queue import Queue
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from neural_data import ReplayData
from tests.neural.neural_data_test import recording, sequence
from neural_features import INPUTS, PLAY
from neural_library import Library, compile_record
from neural_model import Agent, load_tensors, log_probs, save_tensors
from neural_ppo import Rollout, learn
from neural_replay_quality import SOURCE, TRAIN_COLUMNS


def game(kind="train", entry=1, size=3, source="pro"):
    clip = recording(size, source=source)
    for frame in clip["frames"]:
        for car in frame["cars"]:
            car["controls"] = {"boost": True, "throttle": 1.}
    return compile_record(dict(kind=kind, clips=[clip] * 8, cursor={"entry": entry}))


class LibraryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.library = Library(self.root)
        self.data = ReplayData(self.root / "empty")

    def test_dead_reader_retries_from_last_commit_without_waiting_for_signal(self):
        lib = self.library
        lib.receive(dict(kind="invalid", cursor={"entry": 8}), None, None)
        self.addCleanup(lib.close)
        # Use the real shared flag and queue. A dead worker has no thread
        # to acknowledge an Event notification.
        with patch.object(multiprocessing.get_context("spawn"), "Process") as process:
            lib.start()
            process.return_value.is_alive.return_value = False
            process.return_value.exitcode = 1
            lib.refresh(None, "cpu")
            self.assertEqual(lib.phase, "retrying")
            self.assertIsNone(lib.job)
            self.assertEqual(lib.stop.value, 1)
            lib.next_start = 0
            lib.refresh(None, "cpu")
            self.assertEqual(process.call_args.kwargs["args"][1]["cursor"], {"entry": 8})

    def test_resume_consumes_only_committed_rows_and_retains_mixed_slots(self):
        lib = self.library
        lib.receive(game(), None, None)
        self.assertEqual(len(lib.active["data"][0]), 240)
        def mixed(lib):
            cache = tuple(np.zeros(shape, dtype=dtype) for shape, dtype in (
                ((512, INPUTS), np.float32), ((512, 8), np.int64), ((512, TRAIN_COLUMNS), np.float32)))
            return lib.mix(cache, 512)
        x, y, future = mixed(lib)
        self.assertTrue(np.all(future[:64, 14] == 1.))
        self.assertFalse(future[64:128].any())
        lib.accept(128)  # Early stop after one minibatch.
        self.assertIsNone(lib.state["cursor"])
        self.assertEqual((lib.state["rows"], lib.state["trained"]), (64, 0))
        path = self.root / "training.pt"
        save_tensors(path, dict(agent=Agent().state_dict(), library=lib.state))
        resumed = Library(self.root, load_tensors(path)["library"])
        resumed.receive(game(), None, None)
        np.testing.assert_array_equal(mixed(resumed)[0][:64], x[128:192])
        resumed.accept(512)
        self.assertEqual((resumed.state["rows"], resumed.state["trained"], resumed.state["pro"]), (240, 1, 1))
        self.assertEqual(resumed.state["cursor"]["entry"], 1)
        self.assertNotIn("cursor", resumed.metrics())
        self.assertNotIn("pending", resumed.metrics())

    def test_ordered_long_game_restarts_at_the_first_unconsumed_mixed_row(self):
        def prepared():
            return compile_record(dict(kind="train", clips=[sequence(), sequence(8)],
                                       cursor={"entry": 1, "seen": 1, "sampling": 2}))
        lib = self.library
        record = prepared()
        original = record["data"]
        self.assertEqual(len(original[0]), 130)
        self.assertTrue(original[0][:64, PLAY.start].any())
        self.assertTrue(original[0][64:, PLAY.start].any())
        lib.receive(record, None, None)
        lib.mix(None, 130)
        lib.accept(64)
        resumed = Library(self.root, json.loads(json.dumps(lib.state)))
        resumed.receive(prepared(), None, None)
        for remaining, full in zip(resumed.mix(None, 130), original):
            np.testing.assert_array_equal(remaining, full[64:])
        resumed.accept(66)
        self.assertEqual((resumed.state["rows"], resumed.state["trained"]), (130, 1))

    def test_held_and_rejected_never_feed_optimizer(self):
        lib = self.library
        actor = Agent().eval()
        lib.receive(dict(kind="start", eligible=20), actor, "cpu")
        lib.receive(game("held", 1), actor, "cpu")
        for i, kind in enumerate(("duplicates", "invalid", "unmatched"), 2):
            lib.receive(dict(kind=kind, cursor={"entry": i}), actor, "cpu")
        self.assertIsNone(lib.mix(None, 128))
        self.assertTrue(all(p.grad is None for p in actor.parameters()))
        self.assertEqual((lib.state["scanned"], lib.state["trained"], lib.state["held"]), (4, 0, 1))
        self.assertEqual((lib.state["heldRows"], lib.state["heldControls"]), (240, 480))
        self.assertEqual(lib.state["cursor"]["entry"], 4)
        self.assertEqual(compile_record(dict(kind="train", clips=[dict(recording(), frames=[])]))["kind"],
                         "invalid")

    def test_several_sources_mixed_in_order_with_partial_credit_and_held_games(self):
        lib = self.library
        lib.receive(game(size=1), None, None)  # 80 labelled rows.
        lib.receive(game("held", 2), Agent(), "cpu")
        lib.receive(dict(kind="duplicates", cursor={"entry": 3}), None, None)
        lib.receive(game(entry=4, size=2, source="ssl"), None, None)
        lib.receive(game(entry=5, size=1, source="elite"), None, None)
        self.assertEqual(lib.state["scanned"], 0)
        cache = (np.zeros((768, INPUTS), np.float32), np.zeros((768, 8), np.int64),
                 np.zeros((768, TRAIN_COLUMNS), np.float32))
        _, _, future = lib.mix(cache, 768)
        weights = future[:, SOURCE].reshape(-1, 128)
        self.assertFalse(weights[:, 64:].any())
        np.testing.assert_allclose(weights[:, :64].flatten(),
                                   [1.] * 80 + [.95] * 160 + [.65] * 80 + [0.] * 64)
        lib.accept(128)
        self.assertEqual((lib.state["rows"], lib.state["scanned"], lib.state["held"]), (64, 0, 0))
        lib.mix(cache, 768)
        lib.accept(256)
        self.assertEqual((lib.state["scanned"], lib.state["held"], lib.state["duplicates"]), (3, 1, 1))
        self.assertEqual(lib.state["cursor"]["entry"], 3)
        self.assertEqual(lib.state["pending"], dict(cursor={"entry": 4}, offset=112))
        resumed = Library(self.root, json.loads(json.dumps(lib.state)))
        resumed.receive(game(entry=4, size=2, source="ssl"), None, None)
        resumed.receive(game(entry=5, size=1, source="elite"), None, None)
        _, _, future = resumed.mix(None, 1024)
        np.testing.assert_allclose(future[:, SOURCE], [.95] * 48 + [.65] * 80)
        resumed.accept(128)
        self.assertEqual(resumed.state["rows"], 320)
        self.assertIsNone(resumed.state["pending"])
        self.assertEqual(resumed.state["cursor"]["entry"], 5)
        self.assertEqual([resumed.state[k] for k in ("pro", "ssl", "elite", "held")], [1, 1, 1, 1])

    def test_completion_waits_for_all_buffered_updates(self):
        lib = self.library
        lib.job, lib.out = object(), Queue()
        for record in (game(entry=1), game(entry=2), dict(kind="end")):
            lib.out.put(record)
        with patch.object(lib, "close"):
            lib.refresh(None, "cpu")
        self.assertFalse(lib.state["complete"])
        lib.mix(None, 256)
        lib.accept(256)
        self.assertFalse(lib.state["complete"])
        self.assertEqual(lib.state["trained"], 1)
        self.assertEqual(len(lib.mix(None, 256)[0]), 224)
        lib.accept(224)
        self.assertTrue(lib.state["complete"])
        self.assertEqual(lib.state["trained"], 2)
        self.assertEqual(lib.state["maxGames"], 2)

    def test_ppo_uses_entire_streamed_match_even_without_a_random_cache(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            lib = Library(self.root)
            lib.receive(game(source="ssl"), None, None)
            agent = Agent().to(device)
            opt = torch.optim.Adam(agent.parameters(), lr=1e-6)
            x = torch.zeros(256, INPUTS, device=device)
            actions = torch.zeros(256, 8, device=device, dtype=torch.long)
            with torch.no_grad():
                logits, values, _ = agent(x)
                log, _ = log_probs(logits, actions)
            batch = Rollout(x.cpu().numpy(), actions.cpu().numpy(), log.cpu().numpy(), values.cpu().numpy(),
                            np.zeros(256, np.float32), np.full((256, 8), -1, np.int64))
            initial = agent.future.bias.detach().clone()
            steps, rows = learn(agent, opt, batch, self.data, Random(31), 50, device, lambda: None, library=lib)
            self.assertEqual((steps, rows), (4, 240))
            self.assertFalse(torch.equal(initial, agent.future.bias))
            lib.accept(rows)
            self.assertEqual((lib.state["trained"], lib.state["ssl"], lib.state["rows"]), (1, 1, 240))
            json.dumps(lib.metrics())
