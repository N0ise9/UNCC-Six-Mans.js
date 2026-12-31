"""Replay command timing and safe resumption of the large policy."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

import league_design_lessons as lessons
from league_imitation import BASE_WIDTH, FORECAST, V3_WIDTH
from league_large_cpu import INPUTS
from league_play_targets import LABELS, WIDTH
from league_replay_alignment import VERSION, migrate
from league_retention import Retention
from league_stability import Stability
from tests.league.neural_league_replay_features_test import game
from tests.league.neural_league_retention_test import game as retained


RECENT = BASE_WIDTH+V3_WIDTH


class ReplayAlignment(TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_turn_targets_precede_the_observed_rotation_and_never_enter_history(self):
        frames, cars = game(2, 48)
        frames[:, 6] = 0.
        cars[..., 15] = 0.
        baseline = next(lessons.batches(frames, "cpu", large=True))
        # Steering and its first yaw impulse arrive in the same car update.
        cars[6:8, 0, 15] = 1.
        cars[6:8, 0, 12] = 1.
        cars[7, 0, 15] = .25
        cars[6:8, 1, 15] = -.5
        before = frames.copy()
        old = next(lessons.batches(frames, "cpu"))
        data = next(lessons.batches(frames, "cpu", large=True))
        result = next(lessons.batches(frames, "cpu", large=True, validation=True))
        self.assertEqual(old.actions[5*4, 1], 0.)
        self.assertEqual(old.actions[6*4, 1], 1.)
        self.assertEqual(data.actions[5*4, 1], 1.)
        self.assertEqual(data.actions[5*4+1, 1], -.5)
        self.assertEqual(data.actions[6*4, 1], .25)
        self.assertTrue(data.actions[-4:, 1].isnan().all())
        self.assertEqual(data.x[5*4, -16], 0.)
        self.assertEqual(data.x[6*4, -16], 1.)
        self.assertEqual(data.x[7*4, -16], .25)
        self.assertEqual(data.x[7*4, RECENT+1], 1.)
        self.assertEqual(data.x[7*4, RECENT+9], 1.)
        self.assertEqual(result.previous[6*4, 1], 1.)
        # Forecast 100 ms after row 2 looks up the row 5 command.
        self.assertEqual(data.play[2*4, LABELS+WIDTH+1], 1.)
        torch.testing.assert_close(data.actions, result.actions, equal_nan=True)
        torch.testing.assert_close(data.x[:6*4], baseline.x[:6*4])
        torch.testing.assert_close(data.history[:6*4], baseline.history[:6*4])
        np.testing.assert_array_equal(frames, before)

    def test_cuts_unknown_commands_and_both_sides_of_a_chunk_boundary(self):
        for size in (1, 2, 3):
            frames, cars = game(size, 48)
            frames[:, 6] = 0.
            frames[20:, 4] = 1.
            frames[28:32, 6] = 1.
            frames[36:, 0] += .05
            cars[..., 15] = .75
            cars[10, 0, 15] = np.nan
            cars[14, 0, 15] = 1.1
            seats = 2*size
            whole = next(lessons.batches(frames, "cpu", large=True, validation=True))
            for i in (0, 10, 14, 20, 24, 28, 32, 36):
                self.assertEqual(whole.x[i*seats, -16], 0.)
                self.assertEqual(whole.x[i*seats, RECENT+9], 0.)
                if i:
                    self.assertTrue(whole.actions[(i-1)*seats, 1].isnan())
            self.assertEqual(whole.x[11*seats, -16], .75)
            self.assertEqual(whole.x[11*seats, RECENT+9], 0.)
            self.assertEqual(whole.actions[9*seats+1, 1], .75)
            with patch.object(lessons, "spans", return_value=[(0, 0, 7), (0, 7, len(frames))]):
                parts = list(lessons.batches(frames, "cpu", large=True, validation=True))
            for key in ("actions", "previous", "x", "history"):
                combined = torch.cat([getattr(batch, key) for batch in parts])
                torch.testing.assert_close(combined, getattr(whole, key), equal_nan=True)

    def test_legacy_rehearsals_drop_stale_steering_only_and_new_rows_survive_reload(self):
        bank = Retention()
        data = retained(1)
        data.x[:, [-16, RECENT+1, RECENT+9]] = 1.
        bank.observe(data, 2, "pro", 1)
        old = dict(bank.state(), version=2)
        fresh = Retention(old)
        fresh.observe(data, 2, "pro", 2)
        restored = Retention(fresh.state())
        first, second = restored.state()["banks"]["pro", 2]["recent"]
        x, labels = first[1][1:]
        columns = [INPUTS-16, RECENT+1, RECENT+9]
        self.assertFalse(x[:, columns].any())
        start = 8+FORECAST+LABELS+WIDTH
        steering = [1, *(start+1+i*8 for i in range(4))]
        self.assertTrue(labels[:, steering].isnan().all())
        self.assertTrue((labels[:, 0] == .875).all())
        _, new_x, new_labels = second[1]
        self.assertTrue(new_x[:, columns].eq(1.).all())
        self.assertTrue(new_labels[:, steering].isfinite().all())
        self.assertTrue(old["banks"]["pro", 2]["recent"][0][1][2][:, 1].isfinite().all())

    def test_legacy_retention_masks_only_unverifiable_contact_and_conflicting_jump(self):
        bank = Retention()
        sample = retained(1)
        sample.play[:, -3] = 0.
        sample.x[::2, -12] = 1.
        bank.observe(sample, 2, "pro", 1)
        old = dict(bank.state(), version=3)
        migrated = Retention(old)
        migrated.observe(sample, 2, "pro", 2)
        recent = Retention(migrated.state()).state()["banks"]["pro", 2]["recent"]
        _, x, first = recent[0][1]
        second = recent[1][1][2]
        self.assertTrue(first[:, 8+FORECAST-5:8+FORECAST].isnan().all())
        self.assertTrue(first[:, 8:8+FORECAST-5].isfinite().all())
        self.assertTrue(torch.equal(first[:, 5].isnan(), x[:, INPUTS-12] == 1.))
        self.assertTrue(second[:, 5].isfinite().all())
        self.assertTrue(second[:, 8:8+FORECAST].isfinite().all())
        self.assertTrue(old["banks"]["pro", 2]["recent"][0][1][2][:, 5].isfinite().all())

    def test_v2_archives_incompatible_diagnostics_only_once(self):
        from league_learning import Learning
        from pathlib import Path
        from tempfile import TemporaryDirectory
        folder = Path(self.enterContext(TemporaryDirectory()))
        previous = dict(positioning=7, defense=18, jump=.43)
        panel = dict(rows=[dict(trained=45, values=previous)], best=previous)
        design = dict(name="large", drills=dict(positioning=7, defense=18))
        search = dict(replayAlignment=2, trained=46, progress=panel, designs=[design])
        saved = dict(search=search, students=dict(large=dict(metrics=[])), learning=dict(version=1))
        migrate(saved)
        self.assertEqual(panel["best"], dict(defense=18))
        self.assertEqual(design["drills"], dict(defense=18))
        self.assertEqual(panel["rows"][0]["values"], dict(defense=18))
        panel["rows"][0]["values"]["positioning"] = 21
        migrate(saved)
        self.assertEqual(panel["rows"][0]["values"]["positioning"], 21)
        restored = Learning(folder, folder, "source", saved["learning"])
        self.assertEqual(restored.state()["priorProgress"]["rows"][0]["values"]["positioning"], 7)

    def test_migration_keeps_games_weights_and_drills_and_rebaselines_once(self):
        keys, development = ["held-out"], ["rate panel"]
        progress = dict(keys=keys, rows=[dict(trained=29, values=dict(steer=.1)),
                         dict(trained=30, values=dict(jump=.4, recovery=12))],
                        best=dict(steer=.1, recovery=12), next=130)
        row = dict(name="large", validation=dict(steer=.11))
        search = dict(trained=31, progress=progress, designs=[row], champion=3)
        model, optimizer = object(), object()
        student = dict(model=model, optimizer=optimizer, metrics=[[1.]])
        calibration = Stability()
        calibration.scale = .7
        learning = dict(stability=calibration.state(), keys=development, next=130)
        saved = dict(search=search, students=dict(large=student), learning=learning)
        migrate(saved)
        self.assertIs(student["model"], model)
        self.assertIs(student["optimizer"], optimizer)
        self.assertEqual(search["champion"], 3)
        self.assertEqual(search["replayAlignment"], VERSION)
        self.assertEqual(student["metrics"], [])
        self.assertIsNone(row["validation"])
        self.assertEqual(progress["rows"], [dict(trained=30, values=dict(recovery=12))])
        self.assertEqual(progress["best"], dict(recovery=12))
        self.assertIs(progress["keys"], keys)
        self.assertIs(learning["keys"], development)
        self.assertEqual(progress["next"], 31)
        self.assertEqual(learning["next"], 31)
        self.assertEqual(Stability(learning["stability"]).scale, .7)
        student["metrics"].append([2.])
        migrate(saved)
        self.assertEqual(student["metrics"], [[2.]])
        search["replayAlignment"] = VERSION+1
        with self.assertRaises(ValueError):
            migrate(saved)

    def test_v3_preserves_shot_drill_and_older_panels_when_slide_clock_changes(self):
        old = dict(alignment=2, rows=[dict(trained=7)], best={})
        panel = dict(rows=[dict(trained=9, values=dict(positioning=17, handbrake=.7))],
                     best=dict(positioning=17, handbrake=.7))
        design = dict(name="large", drills=dict(positioning=17), validation=dict(buttons=.9))
        search = dict(replayAlignment=3, trained=10, progress=panel, designs=[design],
                      practiceTiming=[[1, 2, 3]]*3)
        saved = dict(search=search, students=dict(large=dict(metrics=[[2]])),
                     learning=dict(priorProgress=old))
        migrate(saved)
        archive = saved["learning"]["priorProgress"]
        self.assertIs(archive["previous"], old)
        self.assertEqual(archive["best"]["handbrake"], .7)
        self.assertEqual(panel["best"], dict(positioning=17))
        self.assertEqual(panel["rows"][0]["values"], design["drills"])
        self.assertNotIn("practiceTiming", search)
        self.assertEqual(panel["next"], 10)
        self.assertIsNone(design["validation"])
        migrate(saved)
        self.assertIs(archive, saved["learning"]["priorProgress"])
