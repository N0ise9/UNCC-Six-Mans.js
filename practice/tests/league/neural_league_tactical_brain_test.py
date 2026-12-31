"""Check watched predictions against the trainer on CPU and keep controls independent."""
from base64 import b64decode
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from league_large import Policy
from league_memory import SHAPE
import league_shadow as shadow
import league_shadow_lan as lan
import league_tactics as tactics
import league_tactics_cpu as cpu
from league_world import World
from match_exchange import values
from match_policy import BASE_WIDTH
from tests.league.neural_league_world_cars_test import timeline


class TacticalBrain(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.home/"match"/lan.FILE
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(428)
            self.student = SimpleNamespace(model=Policy().eval())
            self.world = World("cpu")
            self.world.tactics = tactics.Tactics("cpu")
            self.world.tactics.model.read.weight[:6].normal_(std=.035)
        self.world.counts["updates"] = 642
        self.world.planner.forecast_updates = 354
        self.world.planner.groups = 420
        self.world.planner.updates = 121
        self.world.interactions.updates = 270
        self.world.tactics.counts["updates"] = tactics.WARMUP
        self.assertTrue(lan.publish(self.home, self.student, self.world))

    @torch.no_grad()
    def test_masked_inputs_and_probability_decoding_match_trainer(self):
        self.assertEqual(tactics.WARMUP, cpu.WARMUP)
        weights, count = lan._load(self.path)[-2:]
        self.assertEqual(count, tactics.WARMUP)
        x = torch.cat([timeline(mode)[2].x[:2] for mode in (1, 2, 3)])
        rng = torch.Generator().manual_seed(256)
        commands = torch.rand(len(x), 6, 8, generator=rng)
        commands[1] = torch.nan
        commands[3, :, 2:5] = torch.nan
        args = (x, torch.randn(len(x), 512, generator=rng), commands,
                torch.randn(len(x), 3, 13, generator=rng), torch.randn(len(x), 3, 4, generator=rng))
        predicted = cpu.forecast(weights, *(v.numpy() for v in args))
        expected = self.world.tactics.model(*args)
        for a, b in zip(predicted, expected, strict=True):
            np.testing.assert_allclose(a, b.numpy(), atol=3.e-6)
        # A duel has no teammate, even for the second touch.
        self.assertTrue((predicted[2][:2, :, [10, 14]] == -20.).all())
        anchors = np.zeros((1, len(x), 3, 3), np.float32)
        *_, first, second, possession, goals, opponents = cpu.decode(
            predicted[-1][None], anchors, anchors, (1, 1, 1))
        for a, b in zip((first, second, possession, goals, opponents),
                        tactics.probabilities(expected[-1]), strict=True):
            np.testing.assert_allclose(a[0], b.numpy(), atol=1.e-6)
            np.testing.assert_allclose(a.sum(-1), 1., atol=1.e-6)
        self.assertTrue((second[..., 0] >= first[..., 0]-1.e-6).all())
        self.assertTrue((np.diff(goals[..., 1:], axis=2) >= 0.).all())

    def test_selected_layers_and_mirrored_paths_preserve_all_eight_plays(self):
        n = shadow.PLAYS
        scene = np.zeros((n, 192), np.float32)
        states = np.zeros((n, 4, 96), np.float32)
        raw = np.zeros((n, 4, 31), np.float32)
        scene[5, -1] = states[5, 1, 1] = 1.
        raw[5, 3, 5] = .05
        raw[5, 1, 26] = 20.  # the second rival is closing
        raw[5, 3, 0] = 1.
        valid = np.array([[True, False, False, True, False]])
        ball = np.array([[[0, 0, 93], [300, -315, 105], [560, 980, 150]]]*n)[None]
        for s in (1, -1):
            row = dict(options=[{} for _ in range(n)])
            shadow._tactics([row], (64, scene, states, raw), np.array([5]), (s, s, 1), valid, ball, ball)
            layers = [b64decode(v, validate=True) for v in row["tacticalActivity"]]
            self.assertEqual([len(v) for v in layers], [192, 384, 124])
            self.assertEqual([v[i] for v, i in zip(layers, (-1, 97, 93))], [64]*3)
            for j, play in enumerate(row["options"]):
                h = play["tactics"]["horizons"]
                self.assertEqual([r["ms"] for r in h], [1000, 2000, 3000, 4000])
                self.assertEqual(h[0]["ball"], [s*300, -s*315, 105])
                self.assertEqual(h[3]["ball"], [s*560, s*980, 450 if j == 5 else 150])
                self.assertEqual(h[3]["car"], [s*(2860 if j == 5 else 560), s*980, 150])
                self.assertEqual(len(h[1]["opponents"]), 1)
                if j == 5:
                    self.assertEqual(h[1]["opponents"][0], [0., 1., 0.])
        raw[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            shadow._tactics([{}], (64, scene, states, raw), np.array([5]), (1, 1, 1), valid, ball, ball)

    @torch.no_grad()
    def test_lan_matches_trainer_and_ranking_never_runs_the_display_head(self):
        observer = lan.Observer(self.path.parent)
        command = SimpleNamespace(throttle=.7, steer=.3, pitch=.2, yaw=.1, roll=-.3,
                                  jump=False, boost=True, handbrake=False)
        actions = torch.tensor([values(command)]*2)
        for mode in (1, 2, 3):
            x = timeline(mode)[2].x[[0, mode]].clone()
            if mode == 3:
                x[1, BASE_WIDTH+38+19*2+17] = 1.  # first rival demolished
            past = torch.zeros(2, *SHAPE)
            hidden = self.student.model(x, past)[1]
            with patch.object(self.world.tactics.model, "forward", side_effect=AssertionError):
                ranked, _ = shadow.rank(self.world, x, hidden, actions)
            for side in (0, 1):
                expected = shadow.frames(x.numpy(), actions.numpy(), side, 642,
                    shadow.predictor(self.world, x, hidden, capture=True))[side]
                actual = observer.frame(x[side].numpy(), past[side].numpy(), command, side)
                self.assertEqual(actual["choice"], ranked[side])
                self.assertEqual(expected["choice"], ranked[side])
                self.assertGreater(len(json.dumps(actual, allow_nan=False)), 0)
                for a, b in zip(actual["tacticalActivity"], expected["tacticalActivity"], strict=True):
                    np.testing.assert_allclose(np.frombuffer(b64decode(a), np.int8).astype(int),
                                               np.frombuffer(b64decode(b), np.int8), atol=1)
                for left, right in zip(actual["options"], expected["options"], strict=True):
                    for a, b in zip(left["tactics"]["horizons"], right["tactics"]["horizons"], strict=True):
                        self.assertEqual(len(a["opponents"]), mode-int(mode == 3 and side == 1))
                        for key in ("car", "ball", "carError", "ballError"):
                            np.testing.assert_allclose(a[key], b[key], atol=1)
                        for key in ("goal", "first", "second", "possession", "opponents"):
                            np.testing.assert_allclose(a[key], b[key], atol=2.e-5)

    def test_warmup_legacy_and_corrupt_archives(self):
        self.assertLess(self.path.stat().st_size, lan._MAX_BYTES)
        with np.load(self.path, allow_pickle=False) as z:
            data = dict(z)
        header = data["header"]
        self.assertEqual(header.tolist(), [5, 3, 642, 121, 420, 270, 64])
        for key, value in (("tactics.read.bias", None), ("header", header[:-1]),
                           ("header", np.array([*header[:-1], 63])),
                           ("tactics.scene.bias", np.full(192, np.nan, np.float32)),
                           ("tactics.read.weight", np.zeros((30, 96), np.float32))):
            bad = data.copy()
            if value is None:
                del bad[key]
            else:
                bad[key] = value
            np.savez(self.path, allow_pickle=False, **bad)
            with self.assertRaises(ValueError):
                lan._load(self.path)
        self.world.interactions.updates = 0
        self.assertTrue(lan.publish(self.home, self.student, self.world))
        self.assertEqual(lan._load(self.path)[-4:-2], (None, 0))
        self.world.tactics.counts["updates"] = 63
        self.assertTrue(lan.publish(self.home, self.student, self.world))
        self.assertEqual(len(lan._load(self.path)), 7)
