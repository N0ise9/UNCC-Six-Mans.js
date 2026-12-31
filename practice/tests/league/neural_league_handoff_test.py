"""Replay optimization, frozen controls, and per-spawn kickoff transfer."""
from collections import Counter
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import league_exam as exam
import league_handoff as handoff
from competitive_checks import driver, freeze
from gpu_league import Rivals
from league_imitation import Imitation, lesson
from league_train import Training
from match_freedom import INPUTS
from match_moves import SPAWNS, Sequence
from tests.gpu.neural_gpu_league_test import fields, model
from tests.league.neural_league_replay_features_test import game


class Handoff(TestCase):
    def setUp(self):
        self.t = Training(Path("."))
        self.t.model = model()
        self.t.model.precision = True
        # A blank learner has an all-zero output matrix. Give the shared
        # features a path to the controls, as in a trained replay checkpoint.
        with torch.no_grad():
            self.t.model.model[-1].weight[:5].fill_(.02)
        self.t.report["updates"] = 11
        self.t.champion = freeze(self.t.model, 1)
        self.learner = Imitation(self.t.model)
        self.t.school = SimpleNamespace(learner=self.learner)

    def test_replay_fit_and_forecast_gradients_reach_the_exam_actor(self):
        for size in (1, 2, 3):
            batch = lesson(game(size)[0], "ssl", "cpu")
            if size == 1:
                # Only auxiliary prediction targets. The head is disposable,
                # but its gradients must still change the shared representation.
                batch.actions.fill_(torch.nan)
            old = self.learner.candidate(batch.x)
            self.learner.fit(batch, 1)
            self.learner.update_candidate()
            packet = self.t.freeze_candidate()
            actor = driver(packet)
            report = handoff.verify(self.learner, actor)
            self.assertGreater(report["decisions"], report["midpoints"])
            self.assertGreater(report["midpoints"], 0)
            self.assertEqual(report["buttonDifferences"], 0)
            self.assertLess(report["maxAnalogError"], .00001)
            self.assertFalse(torch.equal(old[:, :5], self.learner.candidate(batch.x)[:, :5]))
            with self.assertRaises(ValueError):
                handoff.verify(self.learner, driver(freeze(self.t.model, 11)))
            with self.assertRaises(ValueError):
                handoff.verify(self.learner, replace(actor, precision=False))

    def test_fresh_check_freezes_routing_and_resumes_without_recalibrating(self):
        with patch.object(handoff, "openings", return_value=(4, dict(direct=[0]))):
            candidate = handoff.prepare(self.learner, self.t.freeze_candidate(), self.t.champion)
        self.t.test = exam.begin(candidate, self.t.champion, seed=12)
        self.assertEqual(self.t.freeze_candidate()["directSpawns"], 4)
        self.t.report["updates"] += 1
        self.learner.candidate[0].weight.fill_(1.)
        disk = BytesIO()
        torch.save(self.t.test, disk)
        disk.seek(0)
        state = torch.load(disk, weights_only=True)
        self.assertEqual(exam.summary(state)["handoff"]["kickoffs"]["direct"], [0])
        worker = driver(state["candidate"])
        self.assertEqual(worker.moves.direct_spawns, 4)
        self.assertEqual(driver(state["champion"]).moves.direct_spawns, 0)
        self.assertFalse((worker.weights[0] == 1.).all())
        self.assertNotIn("directSpawns", self.t.freeze_candidate())
        self.assertFalse(state["scores"])

    def test_compare_outcomes_on_both_colors_and_never_accept_a_miss(self):
        actor = driver(self.t.champion)
        def probe(current, rival, size, seed, side):
            learned = current.moves.direct_spawns
            outcome = Counter(games=1, neutral=1, takerContested=1)
            if learned and side:
                if seed == 0:
                    outcome["unanswered"] = 1
                if seed == 1:
                    outcome["stalled"] = 1
                if seed == 2:
                    outcome["losses"] = 1
                if seed == 3 and size == 3:
                    outcome["takerContested"] = 0
            return SPAWNS[seed], outcome
        with patch.object(handoff, "LAYOUTS", ((1, range(5)), (3, [3]))), \
                patch.object(handoff, "_opening", side_effect=probe):
            mask, summary = handoff.openings(actor, actor)
        self.assertEqual(mask, 16)
        self.assertEqual(summary, dict(attempts=12, contested=9, direct=[2048]))
        self.assertEqual(actor.moves.direct_spawns, 0)

    def test_kickoff_credit_requires_the_designated_car(self):
        from match_openings import CONTEST, Opening
        opening = Opening.__new__(Opening)
        for side in (0, 1):
            opening.taker, opening.side = 1, side
            hits = {side: 10, 1-side: 11}
            self.assertFalse(opening.taker_contested({}))
            self.assertFalse(opening.taker_contested(hits))
            hits[2+side] = 10+CONTEST
            self.assertTrue(opening.taker_contested(hits))
            hits[2+side] += 1
            self.assertFalse(opening.taker_contested(hits))

    def test_roster_calibration_uses_real_rocket_sim_and_cannot_count_as_a_game(self):
        actor = driver(self.t.champion)
        for size in (1, 2, 3):
            line, outcome = handoff._opening(actor, actor, size, 0, size % 2)
            self.assertIn(line, SPAWNS)
            self.assertEqual(outcome["games"], 1)
            self.assertEqual(outcome["stalled"], 1)
            self.assertNotIn("regulation", outcome)

    def test_gpu_and_cpu_keep_identical_routes_across_restart_and_color(self):
        f = fields(2)
        seats = torch.tensor([[False, False, True, True], [True, True, False, False]])
        actor = driver(dict(self.t.champion, directSpawns=5))
        packets = dict(self.t.champion, directSpawns=5), self.t.champion
        opponents = Rivals(f, seats, torch.tensor([False, True]), packets, self.t.model.bias)
        x = torch.zeros(2, 4, INPUTS)
        x[..., 13] = 1.
        for i, line in enumerate(SPAWNS):
            x[..., 0] = line/4100
            opponents.reset(torch.ones(2, dtype=torch.bool))
            taken = opponents.drive(x, f.cars[..., 18], torch.zeros(2, 4, 8))
            self.assertTrue(taken[1].all())
            self.assertEqual(taken[0].tolist(), [not (5 & (1 << i))]*2)
            for d in (1, -1):
                me = SimpleNamespace(direction=d, pos=(d*line, 0, 17), vel=(0, 0, 0), demolished=False)
                frame = SimpleNamespace(me=me, kickoff=True)
                proposal = Sequence().propose(actor.moves, np.zeros(INPUTS), frame, 0)
                self.assertEqual(proposal is not None, bool(taken[0, 0]))
        self.assertTrue(self.t.champion["moves"][0][:, 0, :].any(dim=1).all())
        for mask in (-1, True, 32, None):
            with self.assertRaises(ValueError):
                driver(dict(self.t.champion, directSpawns=mask))
