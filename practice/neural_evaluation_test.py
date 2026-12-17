"""Synthetic checkpoints only. Run with the neural training environment."""
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

import neural_evaluation as evaluation
from neural_model import Agent, NeuralTeam, load_tensors, save_tensors
from neural_play import ScriptedTeam
from neural_trials import play_match
from policy import save_snapshot


WEIGHTS = {"live": {}, "prior": {}, "replays": {}, "timing": {}}


def win(size, seed, blue, orange, *, scene, stop):
    if isinstance(blue, NeuralTeam):
        return (2, 0)
    if isinstance(orange, NeuralTeam):
        return (0, 1)
    return (0, 0)


class AssessmentTests(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.home / "neural"
        self.candidate = self.root / "candidate.pt"
        self.champion = self.root / "champion.pt"
        self.progress = self.root / "assessment-progress.json"
        self.teacher = self.enterContext(patch.object(evaluation, "frozen_teacher", return_value=WEIGHTS))
        self.enterContext(patch.object(evaluation, "held_scenes", return_value={1: [], 2: [], 3: []}))
        self.games = self.enterContext(patch.object(evaluation, "play_match", side_effect=win))
        self.skills = self.enterContext(patch.object(evaluation, "run_skill", return_value=True))

    def record(self, generation):
        data = {"generation": generation, "agent": Agent().state_dict()}
        save_tensors(self.candidate, data)
        return data

    def report(self):
        return json.loads((self.root / "assessment.json").read_text("utf-8"))

    def test_pause_resume_uses_frozen_candidate_teacher_starts_and_completed_games(self):
        first = self.record(2)
        row = {"source": "pro", "ball": [0, 0, 93], "ballVelocity": [0, 200, 0],
               "ballSpin": [0, 0, 0], "cars": [
                   {"p": [500, y, 17], "v": [0, 0, 0], "q": [0, 0, 0, 1],
                    "omega": [0, 0, 0], "boost": 50} for y in (-500, 500)]}
        with patch.object(evaluation, "held_scenes", return_value={1: [row], 2: [], 3: []}):
            with self.assertRaises(InterruptedError):
                evaluation.assess(self.home, lambda: self.games.call_count == 3)
        self.assertEqual(self.report()["completed"], 3)
        self.assertFalse(self.champion.exists())
        self.record(25)
        with self.assertRaises(InterruptedError):
            evaluation.assess(self.home, lambda: self.skills.call_count == 3)
        report = self.report()
        self.assertEqual((report["generation"], report["completed"], report["total"]), (2, 191, 192))
        self.assertFalse(report["passed"])
        self.assertEqual(len(json.loads(self.progress.read_text())["skills"]), 3)
        self.assertTrue(evaluation.assess(self.home))
        self.assertEqual(self.games.call_count, 192)
        self.assertEqual(self.skills.call_count, 1152)
        self.teacher.assert_called_once()
        self.assertEqual(self.games.call_args_list[24].kwargs["scene"], row)
        for start in range(0, 192, 4):
            calls = self.games.call_args_list[start:start + 4]
            self.assertEqual(len({call.args[1] for call in calls}), 1)
            self.assertGreater(calls[0].args[1], 2**63)
            self.assertIsInstance(calls[2].args[2], NeuralTeam)
            self.assertIsInstance(calls[3].args[3], NeuralTeam)
        report = self.report()
        self.assertTrue(report["passed"])
        self.assertEqual(report["completed"], report["total"])
        for stats in report["modes"]:
            self.assertEqual((stats["wins"], stats["goalsFor"], stats["goalsAgainst"]), (32, 48, 0))
        for stats in report["baseline"]:
            self.assertEqual((stats["wins"], stats["draws"], stats["losses"]), (0, 32, 0))
        self.assertEqual(json.loads((self.root / "last-result.json").read_bytes()), report)
        self.assertTrue(evaluation._same(self.champion, first))
        self.assertTrue(evaluation._same(self.root / "champions" / "2.pt", first))
        proof = self.root / "champions" / "2.json"
        self.assertEqual(report["championSha256"], sha256(self.champion.read_bytes()).hexdigest())
        self.assertEqual(json.loads(proof.read_bytes()), report)
        self.assertTrue(all(gate["accepted"] for gate in report["checks"]))
        self.assertFalse(self.progress.exists())
        self.assertFalse((self.root / "testing.pt").exists())
        self.assertFalse((self.root / "testing-context.json").exists())

    def test_changed_or_malformed_inputs_never_publish(self):
        self.assertFalse(evaluation.assess(self.home))
        self.record(2)
        with self.assertRaises(InterruptedError):
            evaluation.assess(self.home, lambda: self.games.call_count >= 1)
        state = json.loads(self.progress.read_text())
        save_snapshot(self.progress, state | {"games": [[True, 0]]})
        with self.assertRaises(ValueError):
            evaluation.assess(self.home)
        save_snapshot(self.progress, state)
        (self.root / "testing.pt").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            evaluation.assess(self.home)
        self.assertFalse(self.champion.exists())

    def test_prior_champion_is_the_baseline_and_is_never_overwritten_on_tie(self):
        champion = self.record(2)
        save_tensors(self.champion, champion)
        saved = self.champion.read_bytes()
        self.assertFalse(evaluation.assess(self.home))
        self.record(25)
        self.assertTrue(evaluation.assess(self.home))
        self.assertIsInstance(self.games.call_args_list[0].args[2], NeuralTeam)
        self.assertFalse(self.report()["passed"])
        self.assertEqual(self.champion.read_bytes(), saved)
        self.assertFalse(evaluation.assess(self.home))
        self.assertEqual(self.games.call_count, 192)

    def test_all_modes_and_skills_required_and_archive_immutable(self):
        data = self.record(25)
        state = {"generation": 25, "incumbent": None, "skills": [True] * len(evaluation.DRILLS),
                 "games": [[int(new), 0] for _, _, _, new, _ in evaluation.GAMES]}
        state["skills"][5] = False
        evaluation._finish(self.root, state, data, lambda: False)
        self.assertFalse(self.report()["passed"])
        self.assertFalse(self.champion.exists())
        state["skills"][5] = True
        archive = self.root / "champions" / "25.pt"
        save_tensors(archive, self.record(30))
        with self.assertRaises(ValueError):
            evaluation._finish(self.root, state, data, lambda: False)
        self.assertEqual(load_tensors(archive)["generation"], 30)
        self.assertFalse(self.champion.exists())

    def test_interruption_after_champion_write_recovers_missing_receipt_once(self):
        data = self.record(25)
        state = {"generation": 25, "incumbent": None, "skills": [True] * len(evaluation.DRILLS),
                 "games": [[int(new), 0] for _, _, _, new, _ in evaluation.GAMES]}
        with patch.object(evaluation, "save_snapshot", side_effect=PermissionError), self.assertRaises(PermissionError):
            evaluation._finish(self.root, state, data, lambda: False)
        saved = self.champion.read_bytes()
        receipt = self.root / "champions" / "25.json"
        self.assertFalse(receipt.exists())
        evaluation._finish(self.root, state, data, lambda: False)
        self.assertTrue(self.report()["passed"])
        self.assertEqual(self.champion.read_bytes(), saved)
        self.assertEqual(json.loads(receipt.read_bytes()), self.report())

    def test_actual_cpu_agent_short_match_and_invalid_weights(self):
        data = self.record(2)
        _, agent = evaluation._checkpoint(self.candidate)
        rival = ScriptedTeam("current", weights=WEIGHTS)
        self.assertEqual(play_match(3, 123, agent, rival, seconds=.2, overtime=.2), (0, 0))
        data["agent"]["actor.bias"][0] = torch.nan
        save_tensors(self.candidate, data)
        with self.assertRaises(ValueError):
            evaluation.assess(self.home)
        self.assertFalse(self.champion.exists())
