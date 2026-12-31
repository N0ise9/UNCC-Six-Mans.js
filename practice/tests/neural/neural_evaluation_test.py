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


def win(size, seed, blue, orange, *, scene, stop, stable_pickups=False):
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
        self.assertEqual((report["generation"], report["completed"], report["total"]), (2, 480, 480))
        self.assertFalse(report["passed"])
        self.assertEqual(len(json.loads(self.progress.read_text())["skills"]), 3)
        self.assertTrue(evaluation.assess(self.home))
        self.assertEqual(self.games.call_count, 480)
        self.assertEqual(self.skills.call_count, 1152)
        self.teacher.assert_called_once()
        self.assertEqual(self.games.call_args_list[24].kwargs["scene"], row)
        for start in range(0, 384, 4):
            calls = self.games.call_args_list[start:start + 4]
            self.assertEqual(len({call.args[1] for call in calls}), 1)
            self.assertGreater(calls[0].args[1], 2**63)
            self.assertIsInstance(calls[2].args[2], NeuralTeam)
            self.assertIsInstance(calls[3].args[3], NeuralTeam)
        report = self.report()
        self.assertTrue(report["passed"])
        self.assertEqual(report["completed"], report["total"])
        for stats in report["modes"]:
            self.assertEqual((stats["wins"], stats["goalsFor"], stats["goalsAgainst"]), (64, 96, 0))
        for stats in report["baseline"]:
            self.assertEqual((stats["wins"], stats["draws"], stats["losses"]), (0, 64, 0))
        for stats in report["direct"]:
            self.assertEqual((stats["wins"], stats["losses"]), (32, 0))
        self.assertEqual(json.loads((self.root / "last-result.json").read_bytes()), report)
        self.assertFalse(self.champion.exists())
        self.assertEqual(evaluation.mode_champions(self.root), {"1": 2, "2": 2, "3": 2})
        self.assertTrue(evaluation._same(self.root / "champions" / "2.pt", first))
        proof = self.root / "champions" / "2.json"
        self.assertEqual(report["championSha256"], sha256(proof.with_suffix(".pt").read_bytes()).hexdigest())
        self.assertEqual(json.loads(proof.read_bytes()), report)
        self.assertTrue(all(gate["accepted"] for gate in report["checks"]))
        self.assertFalse(self.progress.exists())
        self.assertFalse((self.root / "testing.pt").exists())
        self.assertFalse((self.root / "testing-context.json").exists())

    def test_batched_resume_keeps_old_pad_rules_and_commits_only_complete_groups(self):
        save_tensors(self.champion, {"generation": 1, "agent": Agent().state_dict()})
        self.record(2)
        with self.assertRaises(InterruptedError):
            evaluation.assess(self.home, lambda: self.games.call_count == 3)
        state = json.loads(self.progress.read_bytes())
        self.assertEqual(state.pop("pickupRules"), 1)
        save_snapshot(self.progress, state)
        calls = []
        def play(fixtures, stop, heartbeat, *, stable_pickups):
            self.assertFalse(stable_pickups)
            self.assertTrue(evaluation.LEGACY_PAD_TIES.get())
            self.assertEqual(len(fixtures), evaluation.FIELDS)
            heartbeat({"device": "cpu"})
            calls.append(fixtures)
            if len(calls) > 1:
                self.assertEqual(self.report()["completed"], 3 + evaluation.FIELDS)
                raise InterruptedError
            return [(i, 0) for i in range(1, 1+len(fixtures))]

        with patch.object(evaluation.MatchBatch, "play", side_effect=play), self.assertRaises(InterruptedError):
            evaluation.assess(self.home, batched=True)
        resumed = json.loads(self.progress.read_bytes())
        self.assertEqual(resumed["games"][:3], state["games"])
        for i, row in enumerate(resumed["games"][3:]):
            side = evaluation.GAMES[i + 3][-1]
            self.assertEqual(row[side], i + 1)
            self.assertEqual(row[1-side], 0)
        self.assertEqual(len(resumed["games"]), 3 + evaluation.FIELDS)
        self.assertFalse(evaluation.LEGACY_PAD_TIES.get())
        self.assertNotIn("execution", self.report())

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

    def test_confirmation_freezes_mode_and_repeats_only_failed_skill_on_fresh_starts(self):
        self.record(52)
        state, *_ = evaluation._begin(self.home, self.root)
        self.assertEqual(state["version"], 4)
        # Only doubles improves. Eleven of sixteen start groups favor the
        # candidate and a three-miss drop in recovery needs a second look.
        for size, style, i, _, _ in evaluation.GAMES:
            state["games"].append(([1, 0] if i < 11 else [0, 1])
                                  if size == 2 and style == "direct" else [0, 0])
        state["skills"] = [not (size == 2 and skill == "recovery" and new and i < 3)
                           for size, skill, i, new in evaluation.DRILLS]
        save_snapshot(self.progress, state)
        schedule, drills = evaluation._confirmation(state)
        self.assertEqual((len(schedule), len(drills)), (160, 64))
        self.assertEqual({g[2] for g in schedule}, set(range(16, 32)))
        self.assertEqual({d[2] for d in drills}, set(range(32, 64)))
        with self.assertRaises(ValueError):
            evaluation._gates(state)
        with self.assertRaises(InterruptedError):
            evaluation.assess(self.home, lambda: self.games.call_count == 7)
        progress = self.report()["confirmation"]
        self.assertEqual(progress, dict(modes=[2], completed=7, total=160, skillTrials=0, skillTotal=64))
        self.assertFalse(self.report()["checks"])
        self.assertFalse(evaluation.mode_champions(self.root))
        self.record(89)
        with self.assertRaises(InterruptedError):
            evaluation.assess(self.home, lambda: self.skills.call_count == 3)
        self.assertEqual(self.report()["confirmation"]["skillTrials"], 3)
        self.assertEqual(self.report()["skillRules"], 2)
        self.assertTrue(self.skills.call_args.kwargs["strict"])
        self.assertFalse(evaluation.mode_champions(self.root))
        self.assertTrue(evaluation.assess(self.home))
        report = self.report()
        self.assertEqual(report["generation"], 52)
        self.assertEqual(report["approvedModes"], [2])
        self.assertEqual(report["checks"][1]["retested"], ["recovery"])
        self.assertEqual(report["checks"][1]["tolerated"], ["recovery"])
        self.assertEqual(report["checks"][1]["skills"]["recovery"]["trials"], 64)
        self.assertEqual([c.args[1] for c in self.games.call_args_list],
                         [evaluation._seed(52, 2, "match", i) for _, _, i, _, _ in schedule])
        self.assertEqual([c.args[1] for c in self.skills.call_args_list],
                         [evaluation._seed(52, 2, "recovery", i) for _, _, i, _ in drills])
        self.assertEqual(evaluation.approved_checkpoint(self.root, 2, 52)[0]["generation"], 52)
        report["confirmation"]["completed"] -= 1
        with self.assertRaises(ValueError):
            evaluation._verify_confirmation(report)

    def test_in_progress_v4_keeps_previous_skill_checks_after_upgrade(self):
        self.record(67)
        state, *_ = evaluation._begin(self.home, self.root)
        state["skillRules"] = 42
        with self.assertRaises(ValueError):
            evaluation._validate(state)
        del state["skillRules"]
        state["games"] = [[0, 0] for _ in evaluation.GAMES]
        state["skills"] = [True] * (len(evaluation.DRILLS) - 1)
        save_snapshot(self.progress, state)
        self.assertTrue(evaluation.assess(self.home))
        self.assertFalse(self.skills.call_args.kwargs["strict"])
        self.assertNotIn("skillRules", self.report())
        self.assertEqual(self.report()["approvalVersion"], 4)

    def test_legacy_v3_finishes_strictly_even_with_one_missed_drill(self):
        self.record(65)
        state, *_ = evaluation._begin(self.home, self.root)
        state["version"] = 3
        del state["skillRules"]
        del state["extraGames"], state["extraSkills"]
        state["games"] = [[int(new), 0] for _, _, _, new, _ in evaluation.GAMES]
        state["skills"] = [True] * len(evaluation.DRILLS)
        state["skills"][1] = False
        save_snapshot(self.progress, state)
        self.assertTrue(evaluation.assess(self.home))
        self.assertEqual(self.report()["approvedModes"], [2, 3])
        self.assertIn("Regression in ground", self.report()["checks"][0]["reasons"])
        self.assertNotIn("confirmation", self.report())
        self.games.assert_not_called()
        self.skills.assert_not_called()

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
        self.assertEqual(self.games.call_count, 480)

    def test_direct_play_breaks_saturated_ties_and_guards_against_head_to_head_losses(self):
        # Both controllers beat all the reference opponents. Only direct
        # games differ. The seed groups still have just 16 observations.
        state = {"version": 2, "skills": [True] * len(evaluation.DRILLS), "games": []}
        for size, style, _, _, _ in evaluation.GAMES:
            state["games"].append([2, size] if style == "direct" else [4, 1])
        win, tie, loss = evaluation._gates(state)
        self.assertTrue(win["accepted"])
        self.assertEqual(win["better"], 16)
        self.assertEqual(tie["tied"], 16)
        self.assertFalse(tie["accepted"])
        self.assertIn("Regression against direct", loss["reasons"])

    def test_recover_partial_index_publication_and_reject_receipt_changes(self):
        data = self.record(75)
        state = {"version": 2, "generation": 75, "incumbent": None, "incumbents": {},
                 "skills": [True] * len(evaluation.DRILLS),
                 "games": [[int(new and size == 3), 0] for size, _, _, new, _ in evaluation.GAMES]}
        def interrupted(path, value):
            if path.name == "last-result.json":
                raise PermissionError
            save_snapshot(path, value)
        with patch.object(evaluation, "save_snapshot", side_effect=interrupted), self.assertRaises(PermissionError):
            evaluation._finish(self.root, state, data, lambda: False)
        self.assertEqual(evaluation.mode_champions(self.root), {"3": 75})
        evaluation._finish(self.root, state, data, lambda: False)
        proof = self.root / "champions" / "75.json"
        save_snapshot(proof, self.report() | {"approvedModes": [1, 3]})
        with self.assertRaises(ValueError):
            evaluation.approved_checkpoint(self.root, 3, 75)

    def test_partial_approval_next_baseline_and_skill_protection(self):
        self.record(25)
        self.games.side_effect = lambda size, *a, **kw: win(size, *a, **kw) if size != 3 else (0, 0)
        self.skills.side_effect = lambda size, seed, slot, skill, team, *a, **kw: not (
            size == 2 and isinstance(team, NeuralTeam) and skill == "defense")
        self.assertTrue(evaluation.assess(self.home))
        self.assertFalse(self.report()["passed"])
        self.assertEqual(self.report()["approvedModes"], [1])
        self.assertEqual(evaluation.mode_champions(self.root), {"1": 25})
        self.assertEqual(evaluation.approved_checkpoint(self.root, 1, 25)[0]["generation"], 25)
        with self.assertRaises(ValueError):
            evaluation.approved_checkpoint(self.root, 2, 25)
        self.record(50)
        self.games.reset_mock()
        self.games.side_effect = win
        self.skills.side_effect = None
        self.assertTrue(evaluation.assess(self.home))
        self.assertIsInstance(self.games.call_args_list[0].args[2], NeuralTeam)
        self.assertIsInstance(self.games.call_args_list[4].args[2], ScriptedTeam)
        self.assertEqual(evaluation.mode_champions(self.root), {"1": 25, "2": 50, "3": 50})
        self.assertFalse(self.champion.exists())

    def test_legacy_all_modes_and_skills_required_and_archive_immutable(self):
        data = self.record(25)
        state = {"version": 1, "generation": 25, "incumbent": None, "skills": [True] * len(evaluation.DRILLS),
                 "games": [[int(new), 0] for _, _, _, new, _ in evaluation.LEGACY_GAMES]}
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
        state = {"version": 1, "generation": 25, "incumbent": None, "skills": [True] * len(evaluation.DRILLS),
                 "games": [[int(new), 0] for _, _, _, new, _ in evaluation.LEGACY_GAMES]}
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
