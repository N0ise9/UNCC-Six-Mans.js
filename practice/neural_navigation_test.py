"""Verify the route learner and its isolation from published drivers."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from arena import Controls
from neural_experiment import Experiment, directory
from neural_features import POSITION, WIDTH, observe
from neural_match_probe import benchmark
from neural_model import Agent, NeuralTeam, save_tensors
from neural_navigation import NavigationAgent, guidance
from neural_routes_test import approach
from neural_train import start_experiment


class NavigationTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.base = Agent().eval()
        self.agent = NavigationAgent.from_baseline(self.base.state_dict()).eval()

    def test_only_route_history_marks_the_chosen_pickup(self):
        frame = approach()
        frame = replace(frame, pads=((0, -2340, False, 0.), *frame.pads))
        ordinary = NeuralTeam(self.base).prepare([frame], True)[0][0]
        revised = NeuralTeam(self.agent).prepare([frame], True)[0][0]
        self.assertEqual(len(revised), WIDTH * 2)
        self.assertEqual(ordinary[:POSITION.start + 20].tolist(), revised[:POSITION.start + 20].tolist())
        self.assertLess(ordinary[POSITION][20], 0)
        self.assertGreater(revised[POSITION][20], 0)
        self.assertEqual(ordinary[POSITION][25], 1)
        self.assertEqual(revised[POSITION][25], -1)
        x = torch.tensor(revised).unsqueeze(0)
        active, pickup, steer, burn = guidance(x)
        self.assertTrue(active and pickup)
        self.assertFalse(steer or burn)
        delta = (self.agent.action_logits(x) - self.base.action_logits(x))[0]
        self.assertGreater(delta[0, 2], 0)
        self.assertGreater(delta[1, 1], 0)
        self.assertLess(delta[6, 1], 0)
        self.assertEqual(delta[2:5].abs().sum(), 0)
        self.assertEqual(delta[5:, 2].abs().sum(), 0)

    def test_no_guidance_during_kickoff_contact_save_or_flight(self):
        f = approach()
        frames = [replace(f, kickoff=True), replace(f, touched=True),
                  replace(f, me=replace(f.me, grounded=False)),
                  replace(f, ball=(0, -1550, 93)), replace(f, me=replace(f.me, demolished=True))]
        rows = torch.stack([torch.from_numpy(observe(frame, routes=True)) for frame in frames])
        rows = torch.cat([rows, rows[:1].clone()])
        rows[-1] = torch.from_numpy(observe(replace(f, pads=()), routes=True))
        rows[-1, POSITION.start + 19] = 1
        x = torch.cat((rows, rows), dim=1)
        self.assertFalse(guidance(x)[0].any())
        self.assertTrue(torch.equal(self.agent.action_logits(x), self.base.action_logits(x)))
        with self.assertRaises(ValueError):
            NavigationAgent.from_baseline(self.agent.state_dict())

    def test_cancelled_benchmark_returns_no_partial_scores(self):
        with self.assertRaises(InterruptedError):
            benchmark(self.base, self.base, sizes=(1,), pairs=1, seconds=1, stop=lambda: True)


class ExperimentTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.main = self.home / "neural" / "training.pt"
        self.path = directory(self.home)
        self.enterContext(patch("neural_experiment.frozen_teacher", return_value={
            "live": {}, "prior": {}, "timing": {}, "replays": {}}))
        self.enterContext(patch("neural_experiment.historical", return_value=([], [])))
        self.enterContext(patch("neural_competition.source", return_value=self.home))
        self.enterContext(patch("neural_competition.NextoTeam",
                                return_value=lambda frames, reset: [Controls()] * len(frames)))

    def test_only_start_alongside_existing_training_with_opt_in(self):
        with patch("neural_train.subprocess.Popen") as start:
            self.assertIsNone(start_experiment(self.home))
            self.path.mkdir(parents=True)
            (self.path / "enabled").touch()
            self.assertIsNone(start_experiment(self.home))
            start.assert_not_called()
            self.main.touch()
            self.assertIs(start_experiment(self.home), start.return_value)
            self.assertIn("--parent", start.call_args.args[0])

    def test_independent_starts_share_a_seed_and_only_complete_groups_are_saved(self):
        save_tensors(self.main, dict(generation=63, agent=Agent().state_dict()))
        experiment = Experiment(self.home, lambda: False)
        self.addCleanup(experiment.data.close)
        experiment.counts["iterations"] = 70
        seeds = []

        def measure(actor, **options):
            seeds.append(options["seed"])
            torch.rand(1)
            play = dict(touches=3, meanSpeed=950., emptyRate=.25, smallPickups=8, largePickups=1)
            return [dict(games=8, wins=0, draws=0, losses=8, goalsFor=0, goalsAgainst=12,
                         candidate=dict(shots=0, openPlay=play))]

        before = torch.get_rng_state()
        with patch("neural_experiment.benchmark", side_effect=measure):
            experiment.test()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(len(seeds), 5)
        self.assertEqual(seeds[:2], [seeds[0]] * 2)
        self.assertNotEqual(seeds[2], seeds[0])
        self.assertEqual(seeds[2:], [seeds[2]] * 3)
        self.assertEqual([experiment.fresh[k]["iteration"] for k in ("baseline", "initial", "candidate")],
                         [0, 0, 70])
        last = experiment.checkpoint.read_bytes()
        experiment.counts["iterations"] = 250
        with patch("neural_experiment.benchmark", side_effect=[measure(None, seed=1), InterruptedError]):
            with self.assertRaises(InterruptedError):
                experiment.test()
        self.assertEqual(len(experiment.history), 1)
        self.assertEqual(last, experiment.checkpoint.read_bytes())

    def test_update_and_resume_preserve_the_control_and_parent(self):
        playing = Agent().state_dict()
        save_tensors(self.main, dict(generation=97, agent=Agent().state_dict(), playing=playing))
        original = self.main.read_bytes()
        first = Experiment(self.home, lambda: False)
        self.assertTrue(torch.equal(playing["actor.weight"], first.agent.actor.weight))
        baseline = (self.path / "baseline.pt").read_bytes()
        first.run(1)
        self.assertGreater(first.counts["optimizer_steps"], 0)
        self.assertEqual(first.counts["steps"], 1536)
        self.assertGreater(first.agent.navigation[-1].weight.abs().sum(), 0)
        self.assertEqual(self.main.read_bytes(), original)
        save_tensors(self.main, dict(generation=98, agent=Agent().state_dict()))
        second = Experiment(self.home, lambda: True)
        self.assertEqual(second.generation, 97)
        self.assertEqual(second.counts, first.counts)
        self.assertTrue(torch.equal(second.agent.navigation[-1].weight, first.agent.navigation[-1].weight))
        self.assertEqual(second.optimizer.param_groups[1]["lr"], first.optimizer.param_groups[1]["lr"])
        second.run(1)
        status = json.loads((self.path / "status.json").read_bytes())
        self.assertEqual((status["phase"], status["updates"]), ("paused", 1))
        self.assertIsNone(status["candidate"])
        self.assertEqual(baseline, (self.path / "baseline.pt").read_bytes())
        self.assertEqual(sorted(p.name for p in self.main.parent.iterdir()), ["experiments", "training.pt"])
