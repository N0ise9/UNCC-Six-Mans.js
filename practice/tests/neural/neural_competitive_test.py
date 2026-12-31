"""A competitive result must represent one complete, frozen playing model."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from neural_competitive import Competitive, INTERVAL, SEED, start
from neural_match_probe import benchmark
from neural_model import Agent, save_tensors


class CompetitiveTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.home / "neural"
        self.base = self.root / "competitive-base.pt"
        self.training = self.root / "training.pt"
        self.report = self.root / "competitive.json"
        self.source = self.enterContext(patch("neural_competitive.source", return_value=self.home))
        self.weights = Agent().state_dict()
        self.calls = []
        save_tensors(self.base, dict(generation=20, agent=self.weights))
        self.save(21, 1)

    def save(self, generation, bias):
        playing = {**self.weights, "actor.bias": torch.full_like(self.weights["actor.bias"], bias)}
        save_tensors(self.training, dict(generation=generation, agent=self.weights, playing=playing))

    def read(self):
        return json.loads(self.report.read_bytes())

    def measure(self, factory, **options):
        self.assertEqual(options["sizes"], (3,))
        self.assertEqual((options["pairs"], options["seconds"], options["clock"]), (4, 45, 300))
        self.assertTrue(options["lan_kickoff"] and options["stable_pickups"])
        self.assertIsNot(factory(), factory())
        bias = int(factory().agent.actor.bias[0].detach())
        self.calls.append((options["seed"], bias))
        play = dict(touches=5, meanSpeed=1100., meanBoost=40., emptyRate=.14,
                    smallPickups=8, largePickups=2, closestShare=.48, closestDecisions=1000,
                    highTouches=2, highWindows=3, wonHighWindows=1, usefulHighWindows=1,
                    usefulHighTouches=1, landings=5, movingLandings=4)
        return [dict(games=8, wins=0, draws=0, losses=8, goalsFor=0, goalsAgainst=16,
                     candidate=dict(shots=1, openPlay=play), opponent=dict(shots=19, openPlay=play))]

    def test_only_assess_the_playing_copy_and_never_write_a_training_or_lan_file(self):
        original = {path: path.read_bytes() for path in self.root.iterdir()}
        with patch("neural_competitive.benchmark", side_effect=self.measure):
            self.assertTrue(Competitive(self.home, lambda: False).run_next())
            self.assertEqual(set(self.root.iterdir()), {*original, self.report})
            for path, data in original.items():
                self.assertEqual(data, path.read_bytes())
            row = self.read()
            self.assertEqual(row["phase"], "ready")
            self.assertEqual((row["baseline"]["iteration"], row["candidate"]["iteration"]), (20, 21))
            self.assertEqual(row["history"], [row["candidate"]])
            self.assertEqual(row["contest"]["norm"]["movingLandings"], 4)
            self.assertEqual(row["contest"]["nexto"]["shots"], 19)
            seed = row["fresh"]["seed"]
            self.assertNotEqual(seed, SEED)
            self.assertEqual(self.calls, [(SEED, 0), (SEED, 1), (seed, 0), (seed, 1)])
            second = Competitive(self.home, lambda: False)
            self.save(20 + INTERVAL, 2)
            self.assertFalse(second.run_next())
            self.assertEqual(len(self.calls), 4)
            self.save(21 + INTERVAL, 3)
            self.assertTrue(second.run_next())
            result = self.read()
            fresh = result["fresh"]["seed"]
            self.assertNotEqual(seed, fresh)
            self.assertEqual(self.calls[4:], [(SEED, 3), (fresh, 0), (fresh, 3)])
            self.assertEqual(result["history"], [row["candidate"], result["candidate"]])

    def test_interrupted_test_resumes_pinned_generation_without_partial_scores(self):
        with patch("neural_competitive.benchmark", side_effect=self.measure):
            first = Competitive(self.home, lambda: len(self.calls) == 2)
            with self.assertRaises(InterruptedError):
                first.run_next()
            self.assertTrue(first.pending.is_file())
            self.assertIsNone(self.read()["candidate"])
            self.assertIsNone(self.read()["baseline"])
            self.assertEqual(self.read()["testingGeneration"], 21)
            self.save(27, 3)
            self.assertTrue(Competitive(self.home, lambda: False).run_next())
            self.assertFalse(first.pending.exists())
            self.assertEqual([bias for _, bias in self.calls], [0, 1, 0, 1])
            self.assertEqual(self.read()["candidate"]["iteration"], 21)
            self.save(21 + INTERVAL, 4)
            before = self.read()
            with self.assertRaises(InterruptedError):
                Competitive(self.home, lambda: len(self.calls) == 5).run_next()
            self.assertEqual(self.read()["candidate"], before["candidate"])
            self.assertEqual(self.read()["fresh"], before["fresh"])
            save_tensors(self.base, dict(generation=20, agent=Agent().state_dict()))
            with self.assertRaisesRegex(ValueError, "frozen control"):
                Competitive(self.home, lambda: False)

    def test_parent_only_launches_a_configured_benchmark(self):
        with patch("neural_competitive.subprocess.Popen") as launch:
            self.source.return_value = None
            self.assertIsNone(start(self.home, 12))
            launch.assert_not_called()
            self.source.return_value = self.home
            self.assertIs(start(self.home, 12), launch.return_value)
            self.assertEqual(launch.call_args.args[0][-4:], ["--parent", "12", "--home", str(self.home)])
            self.base.unlink()
            self.assertIsNone(start(self.home, 12))
            launch.assert_called_once()

    @skipUnless(os.getenv("NORM_TEST_NEXTO"), "Requires a verified local Nexto installation")
    def test_short_live_opponent_comparison(self):
        self.source.return_value = Path(os.environ["NORM_TEST_NEXTO"])

        def short(factory, **kwargs):
            return benchmark(factory, **(kwargs | {"seconds": 1}))

        with patch("neural_competitive.benchmark", side_effect=short):
            self.assertTrue(Competitive(self.home, lambda: False).run_next())
        result = self.read()
        self.assertEqual(result["contest"]["games"], 8)
        self.assertEqual(result["contest"]["norm"]["closestDecisions"], 6 * 15)
        self.assertAlmostEqual(sum(result["contest"][k]["closestShare"] for k in ("norm", "nexto")), 1.)
