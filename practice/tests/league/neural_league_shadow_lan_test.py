"""CPU comparisons against the learner and the opt-in LAN writer."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from arena import Controls
import league_large
import league_shadow_lan as lan
from league_world import Dynamics, World
from match_brain_lan import LanBrain
from match_exchange import values
from match_free_play import Adapter
from match_freedom import Direct
from simulation import Simulation


class ShadowLanTests(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.home/"match"
        self.path = self.folder/lan.FILE
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(912)
            self.student = SimpleNamespace(model=league_large.Policy().eval())
            self.student.model.memory_pool.weight.normal_(std=.06)
            self.world = SimpleNamespace(models=[Dynamics().eval(), Dynamics().eval()], counts={"updates": 123})
        self.assertTrue(lan.publish(self.home, self.student, self.world))

    @torch.no_grad()
    def test_numpy_mirror_uses_paired_hidden_and_all_six_slots(self):
        rng = np.random.default_rng(25)
        updates, policy, world = lan._load(self.path)
        self.assertEqual(updates, 123)
        x = rng.normal(size=league_large.INPUTS).astype(np.float32)
        history = rng.normal(size=policy.history_shape).astype(np.float32)
        history[:, -1] = 1.
        commands = rng.uniform(-1., 1., size=(1, 8, 6, 8)).astype(np.float32)
        commands[..., 5:] = commands[..., 5:] >= 0.
        commands[:, 0] = np.nan
        commands[:, 1, :, 2:5] = np.nan
        hidden = policy.trace(x, history)[1]
        actual = lan._predict(world, x, hidden, commands)
        obs = torch.from_numpy(x[None])
        expected_hidden = self.student.model(obs, torch.from_numpy(history[None]))[1]
        np.testing.assert_allclose(hidden, expected_hidden[0].numpy(), atol=4e-6)
        expected = self.world.models[0](obs.expand(8, -1), expected_hidden.expand(8, -1),
                                        torch.from_numpy(commands[0]))
        for a, b in zip(actual, expected, strict=True):
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_allclose(a, b.numpy()[None], atol=3e-6)
        self.assertFalse(np.array_equal(actual[0][0, 0], actual[0][0, 1]))

    def test_archive_is_numeric_bounded_and_versioned(self):
        with np.load(self.path, allow_pickle=False) as z:
            arrays = dict(z)
        self.assertTrue(all(a.dtype in (np.float32, np.int64) for a in arrays.values()))
        for key, wrong in (("header", np.array([1, 3, 123], dtype=object)),
                           ("header", np.array([999, 3, 123], np.int64)),
                           ("header", np.array([1, 2, 123], np.int64)),
                           ("header", np.array([1, 3, 0], np.int64)),
                           ("policy.actor.bias", np.ones(13, np.float64)),
                           ("world.scene.bias", np.full(192, np.inf, np.float32)),
                           ("world.seconds", np.zeros((1, 3, 1), np.float32)),
                           ("world.advance.bias_ih", np.zeros(575, np.float32)),
                           ("rogue", np.zeros(1, np.float32))):
            with self.subTest(key=key), patch("pickle.load") as deserialize:
                np.savez(self.path, **{**arrays, key: wrong})
                with self.assertRaises(ValueError):
                    lan._load(self.path)
                deserialize.assert_not_called()
        with ZipFile(self.path, "w") as archive, archive.open("header.npy", "w") as part:
            np.lib.format.write_array_header_1_0(part, dict(descr="<i8", shape=(4096,), fortran_order=False))
        with self.assertRaisesRegex(ValueError, "array extent"):
            lan._load(self.path)

    def test_blended_archive_requires_a_complete_compatible_pair(self):
        with torch.random.fork_rng(devices=[]):
            self.world.blender = SimpleNamespace(model=torch.nn.Sequential(
                torch.nn.Linear(24, 16), torch.nn.SiLU(), torch.nn.Linear(16, 3)))
        self.assertTrue(lan.publish(self.home, self.student, self.world))
        self.assertLess(self.path.stat().st_size, lan._MAX_BYTES)
        updates, _, _, planner, counts, baseline, blender = lan._load(self.path)
        self.assertEqual((updates, planner, counts), (123, None, None))
        self.assertTrue(all(not v.flags.writeable for v in (*baseline.values(), *blender.values())))
        with np.load(self.path, allow_pickle=False) as z:
            arrays = dict(z)
        for key, wrong in (("header", np.array([1, 3, 123], np.int64)),
                           ("baseline.seconds", np.zeros((1, 3, 1), np.float32)),
                           ("baseline.scene.bias", None),
                           ("blender.0.weight", np.zeros((16, 23), np.float32)),
                           ("blender.2.bias", np.zeros(3, np.float64)),
                           ("blender.2.bias", np.full(3, np.inf, np.float32)),
                           ("blender.0.bias", None)):
            with self.subTest(key=key):
                bad = {**arrays, key: wrong}
                if wrong is None:
                    del bad[key]
                np.savez(self.path, **bad)
                with self.assertRaises(ValueError):
                    lan._load(self.path)
        with torch.no_grad():
            self.world.blender.model[2].bias[0] = torch.nan
        self.assertFalse(lan.publish(self.home, self.student, self.world))
        self.assertFalse(self.path.exists())

    @torch.no_grad()
    def test_blended_numpy_matches_torch_before_planner_training(self):
        from tests.league.neural_league_world_cars_test import timeline
        world = World("cpu")
        world.counts["updates"] = 1
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(19)
            world.blender.model[-1].weight.normal_(std=.1)
        world.models[1].read[2].bias[7:10].add_(.2)
        self.assertTrue(lan.publish(self.home, self.student, world))
        _, policy, model, planner, _, baseline, blender = lan._load(self.path)
        self.assertIsNone(planner)
        _, _, batch = timeline(3)
        x = batch.x[3].numpy()
        hidden = policy.trace(x, np.zeros(policy.history_shape, np.float32))[1]
        commands = np.random.default_rng(70).uniform(-1., 1., size=(1, 8, 6, 8)).astype(np.float32)
        commands[..., 5:] = commands[..., 5:] > 0.
        commands[0, 3, :, 2:5] = np.nan
        trace, expected_trace = {}, {}
        actual = lan._forecast(model, baseline, blender, x, hidden, commands, trace=trace)
        expected = world.forecast(torch.from_numpy(x).expand(8, -1), torch.from_numpy(hidden).expand(8, -1),
                                  torch.from_numpy(commands[0]), trace=expected_trace)
        for left, right in zip(actual, expected, strict=True):
            self.assertEqual(left.dtype, np.float32)
            np.testing.assert_allclose(left[0], right.numpy(), atol=4e-6)
        for key in ("contact", "blend"):
            np.testing.assert_allclose(trace[key], expected_trace[key].numpy(), atol=4e-6)
        raw, _ = lan._predict(model, x, hidden, commands)
        self.assertFalse(np.allclose(actual[0][..., 7:10], raw[..., 7:10]))

    def test_busy_write_leaves_only_one_whole_pair_and_reset_clears_it(self):
        self.world.counts["updates"] += 1
        with patch.object(lan, "replace", side_effect=PermissionError("busy")) as attempt:
            self.assertFalse(lan.publish(self.home, self.student, self.world))
            attempt.assert_called_once()
        self.assertEqual(list(self.folder.iterdir()), [self.path])
        self.assertEqual(lan._load(self.path)[0], 123)
        self.assertTrue(lan.publish(self.home, self.student, self.world))
        self.assertEqual(lan._load(self.path)[0], 124)
        self.world.counts["updates"] = 0
        self.assertFalse(lan.publish(self.home, self.student, self.world))
        self.assertFalse(self.path.exists())

    def test_watched_champion_uses_learner_embedding_and_issued_command_off_thread(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(71)
            champion = lan.Policy(league_large.Policy().export())
        sim = Simulation(51, 1)
        sim.reset("midfield")
        frame = sim.neural_frame(1)
        adapter = Adapter(Direct((), precision=True, design=champion), None)
        x = adapter.prepare(frame, None, None)
        history = adapter.weights.motion_history
        history[-1] = 1.
        command = Controls(.123456, -.456789, -.1, .3, .6, True, False, True)
        writer = self.enterContext(ThreadPoolExecutor(max_workers=1))
        brain = LanBrain(self.home, writer)
        self.assertFalse(brain.wants(frame))
        (self.folder/"brain-watch").touch()
        brain.refresh()
        play = object()
        threads = []

        def sample(tick, me=frame.me):
            f = replace(frame, time=tick/15., me=me)
            self.assertTrue(brain.wants(f))
            brain.offer(play, adapter.weights, 55, f, x, command)
            brain.pending.result(5)
            packet = json.loads((self.folder/"brain-lan.json").read_bytes())
            self.assertEqual(packet["frames"][-1]["tick"], tick)
            return packet["frames"][-1]

        def capture(obs, actions, side, updates, predict):
            threads.append(get_ident())
            predict(np.broadcast_to(actions[:, None, None, :], (1, 8, 6, 8)))
            return [dict(updates=updates)]

        with patch("league_shadow.frames", side_effect=capture) as frames, \
                patch.object(lan, "_predict", wraps=lan._predict) as mirror, \
                patch.object(lan, "_load", wraps=lan._load) as load:
            row = sample(0)
            self.assertEqual(row["shadow"], {"updates": 123})
            self.assertNotEqual(threads[0], get_ident())
            obs, actions, side = frames.call_args.args[:3]
            self.assertEqual(side, 1)
            np.testing.assert_array_equal(obs, x[None])
            np.testing.assert_array_equal(actions, np.array([values(command)], np.float32))
            hidden = mirror.call_args.args[2]
            np.testing.assert_array_equal(hidden, brain.observer.pair[1].trace(x, history)[1])
            self.assertFalse(np.array_equal(hidden, champion.trace(x, history)[1]))
            self.assertNotIn("shadow", sample(1, replace(frame.me, demolished=True)))
            frames.assert_called_once()
            self.assertEqual(sample(2)["shadow"], row["shadow"])
            load.assert_called_once()
            frames.side_effect = RuntimeError("broken observer")
            self.assertNotIn("shadow", sample(3))
            frames.side_effect = lambda *args: [dict(invalid=np.nan)]
            self.assertNotIn("shadow", sample(4))
            frames.side_effect = capture
            np.savez(self.path, header=np.array([999, 3, 123], np.int64))
            self.assertNotIn("shadow", sample(5))
            self.assertIsNone(brain.observer.pair)
            self.path.unlink()
            self.assertNotIn("shadow", sample(6))
            self.world.counts["updates"] += 1
            self.assertTrue(lan.publish(self.home, self.student, self.world))
            self.assertEqual(sample(7)["shadow"], {"updates": 124})
        real = sample(8)["shadow"]
        self.assertEqual(len(real["options"]), 8)
        self.assertEqual(real["options"][0]["kind"], "driver")
        np.testing.assert_allclose(real["options"][0]["action"], values(command), atol=5.1e-6)
