"""Durable isolation between the selector, control learner and held-out tests."""
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from arena import Controls
from match_coach import LABEL, PEDAL, demonstration_loss
from match_exchange import Exchange
from match_freedom import INPUTS, sample
from match_independent import Independent
from match_learn import network
from match_policy import INDEX
from match_train import Training
from simulation import Simulation
from tests.match.test_match_demonstrations import scene


class IndependentTraining(TestCase):
    def test_mixed_practice_alternates_lan_retries_and_native_opponents(self):
        free = Independent(dict(generation=100), network())
        standard = object()
        replay = SimpleNamespace(cars=range(4), side=1)
        lan = SimpleNamespace(cars=range(6), side=0)
        retry = SimpleNamespace(cars=range(2), side=1)
        free.mistakes.append(retry)
        seeds = set()

        def submit(reference, actor, mode, side, exercise, seed, seconds, training):
            self.assertIs(reference, free.reference)
            self.assertIsNotNone(actor)
            self.assertTrue(training)
            self.assertNotIn(seed, seeds)
            seeds.add(seed)
            self.assertIs(exercise.weights, standard if exercise.rival == "standard" else None)
            if exercise.source != "varied":
                self.assertEqual((mode, side, seconds), (len(exercise.start.cars)//2, exercise.start.side, 8))
            return exercise.source, exercise.rival, seconds

        regular = [("varied", "protected", 12), ("varied", "standard", 12)]
        with patch("match_lan_experience.from_replay", return_value=replay), \
                patch("match_lan_experience.recent", return_value=lan) as recent:
            jobs = free.practice(submit, 102, home=Path(), standard=standard, nexto=True,
                                 examples=[(scene(0, 2200.)[0], None, .8)])
            self.assertEqual(jobs, regular+[("replay", "standard", 8), ("lan", "protected", 8),
                                            ("varied", "Nexto", 8)])
            self.assertEqual(free.practice(submit, 103, home=Path(), standard=standard, nexto=True),
                             regular+[("retry", "protected", 8)])
            recent.assert_called_once()
            self.assertFalse(free.mistakes)
            self.assertEqual(free.practice(submit, 104, standard=standard, nexto=False), regular)

    def test_nexto_tests_pair_colors_rotate_after_resume_and_never_supply_lessons(self):
        model = network()
        report = dict(generation=100)
        free = Independent(report, model)
        seen = []
        def play(case, reference, actor, *, home):
            self.assertIs(reference, free.reference)
            seen.append((case, actor is not None))
            won = int(actor is not None)
            return dict(windows=1, wins=won, draws=1-won, goalsFor=won, shots=won, touches=1), {}

        with patch("match_learner_probe.play", play):
            for step in range(10):
                if step == 2:
                    free = Independent(deepcopy(report), model, free.state())
                    self.assertEqual(len(free.matches), 2)
                free.compare_nexto(Path(), 101+step)
                cases = seen[-4:]
                self.assertEqual([c for c, learner in cases if learner], [c for c, learner in cases if not learner])
                self.assertEqual({c.side for c, _ in cases}, {0, 1})
                self.assertEqual({(c.seconds, c.size) for c, _ in cases}, {(8, 1+step%3)})
                self.assertEqual(len({(c.seed, c.start) for c, _ in cases}), 1)
        self.assertEqual(len({c.seed for c, _ in seen}), 10)
        result = free.report["nexto"]
        self.assertEqual(result["modes"], [1, 2, 3])
        self.assertEqual((result["candidate"]["wins"], result["reference"]["draws"]), (18, 18))
        self.assertFalse(any(free.report["totals"].values()))
        self.assertFalse(any(free.report["exchange"].values()))
        self.assertFalse(any(free.lessons.values()))
        self.assertEqual(free.learner.steps, 0)

    def test_verified_feedback_teaches_selector_without_copying_controls_or_retrying_retries(self):
        model = network()
        free = Independent(dict(generation=50), model)
        sim = Simulation(17, 1)
        sim.reset("attack")
        before = scene(0, 5080.)
        exchange = Exchange(0, None)
        exchange.observe(sim, before, 0, True, [Controls(1.)])
        exchange.step(0, before, scene(1, 5220., 1800., touches=(0,), scores=(1, 0)),
                      [Controls(1., .4), Controls()], False)
        shot, = exchange.finish()["discoveries"]
        invalid = (shot[0], "unknown", *shot[2:])
        rng = np.random.default_rng(11)
        weights = free.learner.export()
        obs = np.zeros(INPUTS, np.float32)
        futures = []
        for source, rival in (("replay", "standard"), ("varied", "Nexto"), ("retry", "protected")):
            path = [(sample(weights, obs, rng)[1], .01*i, i == 19) for i in range(20)]
            future = Future()
            future.set_result(dict(source=source, rival=rival, mistakes=[source], paths=[path],
                                   lessons=[(obs, Controls(1.), 1.)]*3 if rival != "protected" else [],
                                   discoveries=[shot, invalid] if source == "varied" else [],
                                   counts=dict(games=1, decisions=20)))
            futures.append(future)
        row, = free.learn(futures)
        self.assertEqual(row[LABEL], INDEX["ground"])
        self.assertFalse(row[PEDAL:].any())
        demonstration_loss(model, torch.from_numpy(row[None])).backward()
        self.assertLess(model[4].bias.grad[INDEX["ground"]].item(), 0.)
        self.assertFalse(model.execution.weight.grad.any())
        self.assertEqual(list(free.mistakes), ["replay", "varied"])
        self.assertEqual(free.report["exchange"]["lessonUses"], 2)
        self.assertEqual(free.report["totals"]["decisions"], 60)
        resumed = Independent(dict(generation=51, freedom=deepcopy(free.report)), model, free.state())
        self.assertEqual(resumed.report["exchange"], free.report["exchange"])
        self.assertFalse(resumed.mistakes)
        self.assertFalse(any(resumed.lessons.values()))

    def test_separate_training_control_and_matched_exams_resume_from_fixed_foundation(self):
        with TemporaryDirectory() as folder, patch("academy_workers.require_capacity"), \
                patch("match_skills.Skills") as skills, patch("neural_sparring.available", return_value=False):
            home = Path(folder)
            (home/"match").mkdir()
            skills.validate.return_value = dict(count=84, run=7, generation=500)
            t = Training(home, 12, cpu=True)
            t.open()
            t.report.update(generation=7000, stage=7)
            t.save()
            trainer = Training(home, 12, cpu=True)
            trainer.open()
            free = trainer.independent
            self.assertIsNotNone(free)
            original = free.reference[0].copy()
            self.assertFalse(free.reference[0].flags.writeable)
            with torch.no_grad():
                trainer.model[0].weight.add_(1.)
            # A tiny behavioral batch. No worker, live status, or real files.
            jobs = []
            def submit(reference, weights, mode, side, start, seed, seconds, training):
                self.assertIs(reference, free.reference)
                jobs.append((weights is not None, mode, side, start, seed, training))
                result = Future()
                counts = dict(games=1, draws=1, decisions=0)
                paths = []
                if training:
                    rng = np.random.default_rng(seed)
                    obs = np.zeros(INPUTS, np.float32)
                    path = [(sample(weights, obs, rng)[1], i*.01, i == 19) for i in range(20)]
                    paths.append(path)
                    counts["decisions"] = len(path)
                result.set_result(dict(counts=counts, paths=paths))
                return result
            free.learn(free.practice(submit, 7001))
            free.compare(submit, 7001)
            self.assertEqual(len(jobs), 14)
            self.assertEqual({j[1] for j in jobs[2:]}, {1, 2, 3})
            for a, b in zip(jobs[2::2], jobs[3::2], strict=True):
                self.assertTrue(a[0] and not b[0])
                self.assertEqual(a[1:], b[1:])
                self.assertFalse(a[-1])
                self.assertNotIn(a[4], {j[4] for j in jobs[:2]})
            self.assertEqual(free.report["totals"]["decisions"], 40)
            self.assertEqual(free.report["totals"]["games"], 2)
            self.assertEqual(free.report["benchmark"]["reference"]["games"], 6)
            self.assertEqual(trainer.report["totals"]["games"], 0)
            trainer.report["generation"] += 1
            trainer.save()
            resumed = Training(home, 12, cpu=True)
            resumed.open()
            other = resumed.independent
            self.assertEqual(other.report["foundationGeneration"], 7000)
            self.assertEqual(other.report["updates"], 1)
            np.testing.assert_array_equal(original, other.reference[0])
            self.assertFalse(np.array_equal(original, resumed.model[0].weight.detach().numpy()))
            for a, b in zip(other.learner.export(), free.learner.export(), strict=True):
                np.testing.assert_array_equal(a, b)
            with self.assertRaises(ValueError):
                Independent(resumed.report, resumed.model)
