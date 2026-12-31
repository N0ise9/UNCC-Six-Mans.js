import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import league_imitation as imitation
import league_modes
import league_replay as replay
from match_freedom import DirectLearner
from tests.league.neural_league_replay_features_test import game


def training():
    return SimpleNamespace(model=DirectLearner("cpu"), home=Path("."), workers=1,
                           stopped=lambda: False, test=None,
                           report=dict(updates=0, waves=0, nextExam=150, strengthHistory=[]))


def archive(items):
    for i, (key, frames) in enumerate(items, 1):
        yield dict(index=i, total=len(items), signature="testing"), key, "ssl", frames


class ReplayTests(unittest.TestCase):
    @patch.object(replay, "READER", Path(__file__))
    def test_wall_clock_rate_includes_non_training_files_and_resets(self):
        school = replay.ReplaySchool(training())
        s = school.study
        school.measure(0.)
        s.update(index=50, examples=2500)
        school.measure(10.)
        self.assertNotIn("filesPerSecond", s)
        s.update(index=160, examples=4000)
        school.measure(20.)
        self.assertEqual((s["filesPerSecond"], s["examplesPerSecond"]), (8., 200))
        s.update(index=400, examples=10000)
        school.measure(140.)
        self.assertEqual((s["filesPerSecond"], s["examplesPerSecond"]), (2., 50))
        s.update(index=3, examples=10400)
        school.measure(141.)
        self.assertNotIn("filesPerSecond", s)
        self.assertNotIn("examplesPerSecond", s)

    def test_no_cross_play_or_future_inputs(self):
        rows, cars = game(size=1, n=240)
        cars[:, :, :2] = 1000
        rows[:, 10:13] = 0
        cars[44, 0, 14:19] = np.nan
        cars[47:50, 1, 20] = 1.
        cars[47:50, 1, 16] = 0.
        a = imitation.lesson(rows, "pro", "cpu")
        self.assertEqual(a.actions.shape, (480, 8))
        self.assertTrue(a.actions[88].isnan().all())
        self.assertEqual(a.actions[95:101:2, 5].tolist(), [1., 0., 0.])
        self.assertEqual(a.future.shape, (480, imitation.FORECAST))
        self.assertTrue(a.future[238:, :3][0].isnan().all())
        self.assertTrue(a.future[0, :18].isfinite().all())
        self.assertTrue(a.future[:, 21:33].isnan().all())
        cars[16:, 0, 0] = 2000
        cars[15:, 0, 14:19] = 1.
        b = imitation.lesson(rows, "elite", "cpu")
        self.assertTrue(torch.equal(a.x[:32], b.x[:32]))
        self.assertFalse(torch.equal(a.future[30, :3], b.future[30, :3]))
        self.assertTrue((b.weight == .65).all())

    def test_contacts_and_displacements_for_both_teams(self):
        rows, cars = game(size=1, n=120)
        cars[:, :, :2] = 1000.
        cars[15, 0, :2] = 0.
        rows[:, 10:13] = 0.
        rows[15:, 11] = 900.
        rows[:, 8] = np.maximum(np.arange(120)-15, 0)*30.
        data = imitation.lesson(rows, "ssl", "cpu")
        self.assertEqual(data.future[:2, 33].tolist(), [1., 0.])
        self.assertEqual(data.future[0, 34], .5)
        self.assertGreater(data.future[0, 36], 0.)
        self.assertAlmostEqual(data.future[0, 10].item(), -data.future[1, 10].item())
        self.assertTrue(data.future[1, 34:].isnan().all())

    def test_mask_removes_both_sources_of_last_action(self):
        rows, _ = game()
        x = imitation.lesson(rows, "pro", "cpu").x
        before = x.clone()
        imitation.mask_history(x, 0)
        start = imitation.BASE_WIDTH+imitation.V3_WIDTH
        self.assertFalse(x[:, start:start+12].any())
        self.assertFalse(x[:, -17:-9].any())
        self.assertTrue(torch.equal(before[:, :start], x[:, :start]))

    def test_practice_can_recover_from_mismatched_controls_without_corrupting_physics(self):
        rows, _ = game()
        data = imitation.lesson(rows, "ssl", "cpu")
        x, y = data.x.clone(), data.actions.clone()
        imitation.perturb_history(x, probability=1.)
        start = imitation.BASE_WIDTH+imitation.V3_WIDTH
        self.assertFalse(torch.equal(x[:, start:start+12], data.x[:, start:start+12]))
        self.assertFalse(torch.equal(x[:, -17:-9], data.x[:, -17:-9]))
        self.assertTrue(torch.equal(x[:, :start], data.x[:, :start]))
        self.assertTrue(torch.equal(x[:, start+12:-17], data.x[:, start+12:-17]))
        self.assertTrue(torch.equal(x[:, -9:], data.x[:, -9:]))
        torch.testing.assert_close(data.actions, y, equal_nan=True)

    def test_perturbation_keeps_command_masks_and_midpoint_timing_consistent(self):
        rows, raw = game(size=1)
        raw[1, 1, 14:19] = [np.nan, .4, 0., 1., 0.]
        raw[2, 1, 14:19] = [.7, -.3, 1., 0., 1.]
        start = imitation.BASE_WIDTH+imitation.V3_WIDTH
        x = imitation.lesson(rows, "pro", "cpu").x
        before = x.clone()
        # Swap seats on each tick, then copy a midpoint's history to a
        # main tick to exercise commands with different temporal offsets.
        order = torch.arange(len(x)) ^ 1
        order[4], order[6] = 7, 5
        imitation.perturb_history(x, probability=1., order=order)
        recent = x[:, start:start+12]
        command = x[:, -17:-9]
        torch.testing.assert_close(x[:2], before[:2])
        self.assertFalse(recent[:4].any())
        torch.testing.assert_close(recent[4, 8:10], torch.tensor([0., 1.]))
        torch.testing.assert_close(command[4, :5], recent[4, :5])
        torch.testing.assert_close(command[4, 5:], torch.tensor([0., 1., 0.]))
        torch.testing.assert_close(recent[4, 5:8], torch.tensor([-1., 1., -1.]))
        torch.testing.assert_close(command[7, :2], before[6, -17:-15])
        self.assertFalse(command[4, 0])
        self.assertEqual(recent[4, 1], .4)

    def test_air_availability_and_values_do_not_identify_shuffled_history(self):
        rows, _ = game(size=3, n=160)
        x = imitation.lesson(rows, "pro", "cpu").x
        start = imitation.BASE_WIDTH+imitation.V3_WIDTH
        a, b = x.clone(), x.clone()
        with torch.random.fork_rng(devices=[]):
            for batch, swap in ((a, 0.), (b, 1.)):
                torch.random.default_generator.manual_seed(137)
                imitation.perturb_history(batch, probability=swap, order=torch.arange(len(x)) ^ 1)
        self.assertFalse(torch.equal(a[:, -17:-15], b[:, -17:-15]))
        for s in (slice(start+2, start+5), slice(start+10, start+11), slice(-15, -12)):
            torch.testing.assert_close(a[:, s], b[:, s])
        valid = x[:, start:start+10].any(1)
        for batch in (a,b):
            known = batch[:, start+10].bool()
            self.assertTrue((valid & ~known).any())
            self.assertTrue((valid & known).any())
            self.assertFalse(batch[~known, start+2:start+5].any())
            self.assertFalse(known[~valid].any())
            main = batch[:, 193] == 0
            torch.testing.assert_close(batch[main, start:start+5], batch[main, -17:-12])

    def test_known_control_comparison_changes_only_the_availability_flag(self):
        rows, _ = game(size=2)
        x = imitation.lesson(rows, "pro", "cpu").x
        target = x.clone()
        start = imitation.BASE_WIDTH+imitation.V3_WIDTH
        target[:, start+10] = x[:, start+8]
        self.assertFalse(x[:, start+10].any())
        imitation.known_controls(x)
        self.assertTrue(x[:, start+10].any())
        torch.testing.assert_close(x, target)

    @patch.object(replay, "READER", Path(__file__))
    def test_upgrade_previous_validation_window_without_mixing_score_definitions(self):
        t = training()
        school = replay.ReplaySchool(t)
        rows, _ = game(size=2, n=96)
        school.validate(rows, "ssl")
        saved = school.state(0)
        s = t.report["replayStudy"]
        saved["checks"] = [saved["checks"][0][:4]]*replay.WINDOW
        saved["lastScore"] = 88.
        s["validation"] = 160
        for key in ("controlValidationSince", "knownControls", "knownControlsBaseline"):
            del s[key]
        upgraded = replay.ReplaySchool(t, saved)
        self.assertIsNone(upgraded.last_score)
        self.assertEqual(s["controlValidationSince"], 160)
        upgraded.validate(rows, "ssl")
        self.assertEqual(len(upgraded.checks), replay.WINDOW)
        self.assertEqual(s["validation"], 161)
        self.assertIsNotNone(s["knownControlsBaseline"])
        self.assertEqual(s["knownControls"], s["knownControlsBaseline"])
        self.assertFalse(upgraded.learner.optimizer.state)
        again = replay.ReplaySchool(t, upgraded.state(0))
        self.assertEqual(s["controlValidationSince"], 160)
        self.assertEqual(again.checks, upgraded.checks)

    def test_missing_buttons_and_no_press_do_not_score(self):
        driver = DirectLearner("cpu")
        y = torch.ones(8, 8)
        y[0, :] = torch.nan
        y[1:4, 5] = 0.
        raw = torch.zeros(8, 14)
        counts = imitation._counts(raw, driver.bias, y).tolist()
        self.assertEqual(counts[2:4], [7, 7])
        self.assertEqual(counts[10:], [4., 7., 7.])
        self.assertEqual(imitation.scores([counts])["jumpF1"], 0.)
        self.assertIsNone(imitation.scores([[0.]*13]))

    @patch.object(replay, "READER", Path(__file__))
    def test_resume_atomic_with_duplicate_bad_game_and_no_holdout_gradient(self):
        t = training()
        clean, _ = game(size=3, n=160)
        a, b, v = "1"*64, "2"*64, "0"*64
        self.assertTrue(replay.held_out(v))
        self.assertFalse(replay.held_out(a))
        school = replay.ReplaySchool(t)
        school.reader = archive([(v, clean)])
        original = [x.detach().clone() for x in t.model.model.parameters()]
        # Simulate pausing just after validation and before the next game.
        pauses = iter([False, True])
        t.stopped = lambda: next(pauses)
        school.step(t)
        self.assertEqual(t.report["replayWaves"], 0)
        self.assertFalse(school.learner.optimizer.state)
        self.assertTrue(all(torch.equal(p, p0) for p, p0 in zip(t.model.model.parameters(), original)))
        t.stopped = lambda: False
        school.reader = archive([(a, clean), (a, clean), ("3"*64, None), (b, clean), ("4"*64, clean)])
        school.step(t)
        self.assertEqual(t.model.steps, 1)
        self.assertTrue(any(not torch.equal(p, p0) for p, p0 in zip(t.model.model.parameters(), original)))
        for avg, p, p0 in zip(school.learner.candidate.parameters(), t.model.model.parameters(), original):
            torch.testing.assert_close(avg, torch.lerp(p0, p, .025))
        s = t.report["replayStudy"]
        self.assertEqual((s["validation"], s["trained"], s["duplicates"], s["skipped"]), (1, 3, 1, 1))
        self.assertEqual(s["examples"], 3*6*160)
        self.assertEqual(s["byMode"]["3"], 3)
        self.assertEqual(s["bySource"]["ssl"], 3)
        self.assertEqual(s["passes"], 6)
        f = io.BytesIO()
        torch.save(school.state(1), f)
        f.seek(0)
        saved = torch.load(f, weights_only=True)
        again = replay.ReplaySchool(t, saved)
        self.assertEqual(again.seen, school.seen)
        self.assertEqual(again.cursor, school.cursor)
        self.assertEqual(again.checks, school.checks)
        self.assertTrue(again.learner.optimizer.state)
        for a, b in zip(again.learner.candidate.parameters(), school.learner.candidate.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(all(torch.equal(p, p0) for p, p0 in
                            zip(again.learner.original.parameters(), original)))
        saved["waves"] = 2
        with self.assertRaises(ValueError):
            replay.ReplaySchool(t, saved)

    def test_long_overtime_does_not_duplicate_examples(self):
        rows, _ = game(size=2, n=96)
        with patch.object(replay, "MAX_ROWS", 96):
            parts = list(replay.lessons(rows, "ssl", "cpu"))
        self.assertEqual(len(parts), 4)
        result = imitation.combine(parts)
        ref = imitation.lesson(rows, "ssl", "cpu")
        for actual, wanted in zip(result, ref):
            torch.testing.assert_close(actual, wanted, equal_nan=True)

    @patch.object(replay, "READER", Path(__file__))
    def test_mixing_needs_field_evidence_and_preserves_rotation(self):
        t = training()
        s = replay.ReplaySchool(t)
        t.report["duelFocusSince"] = 0
        study = s.study
        study.update(trained=25000, validation=32, heldOut={"score": 90}, baseline={"score": 50},
                     knownControls={"score": 64}, knownControlsBaseline={"score": 50},
                     noHistory={"score": 55}, noHistoryBaseline={"score": 55})
        results = [dict(candidateUpdate=i, headToHead=dict(games=24, wins=13, draws=0),
                        promote=False) for i in range(1, 4)]
        self.assertEqual(replay.next_share(study, results), 100)
        study["noHistory"]["score"] = 65
        study["knownControls"]["score"] = 51
        self.assertEqual(replay.next_share(study, results), 100)
        study["knownControls"]["score"] = 64
        self.assertEqual(replay.next_share(study, results[:2]), 100)
        self.assertEqual(replay.next_share(study, results), 75)
        study["epoch"] = 2
        study["replayPct"] = 75
        self.assertEqual(replay.next_share(study, results), 40)
        played = []
        for i in range(16):
            if s.due(t.report):
                t.report["replayWaves"] += 1
            else:
                played.append(league_modes.next_mode(t.report))
            t.report["waves"] += 1
        self.assertEqual(played, [1, 2, 1, 3])
        study["replayPct"] = 40
        self.assertEqual(replay.next_share(study, results), 40)
        results[-1]["promote"] = True
        self.assertEqual(replay.next_share(study, results), 10)

    @patch.object(replay, "READER", Path(__file__))
    def test_first_pass_defers_an_earned_mix_across_resume_and_epoch_boundary(self):
        t = training()
        school = replay.ReplaySchool(t)
        school.study.update(trained=2000, replayPct=75)
        saved = school.state(0)
        for _ in range(2):
            school = replay.ReplaySchool(t, saved)
            self.assertEqual(school.study["resumeReplayPct"], 75)
            self.assertEqual(school.study["replayPct"], 100)
            self.assertTrue(school.due(t.report))  # wave zero otherwise runs PPO
            saved = school.state(0)
        school.reader = archive([])
        school.step(t)
        self.assertEqual(school.study["epoch"], 2)
        t.report["updates"] = 12000
        school = replay.ReplaySchool(t, school.state(0))
        self.assertFalse(school.due(t.report))
        self.assertEqual(school.study["replayPct"], 75)
        self.assertNotIn("resumeReplayPct", school.study)
        self.assertEqual(school.study["stageSince"], 12000)
        self.assertEqual(sum(school.due(dict(t.report, waves=i)) for i in range(20)), 15)
