"""Full replay lessons, time-aligned consequences and independent diagnostics."""
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

import league_imitation as imitation
import league_play_targets as plays
import league_replay as replay
from league_benchmarks import Benchmarks
from match_freedom import DirectLearner
from tests.league.neural_league_replay_features_test import game
from tests.league.neural_league_replay_test import archive, training


def play(size=2):
    rows, cars = game(size, 200)
    rows[:, 2] = rows[:, 6] = 0
    rows[:, 7:16] = 0
    rows[:, 9] = 93
    cars[..., :6] = 0
    cars[..., 0] = 1500
    cars[..., 2] = 17
    cars[..., 14:] = 0
    # Blue slot zero accelerates to a clean hit at one second.
    cars[:, 0, 0] = 0
    cars[:, 0, 1] = (np.arange(200)-30)*25
    rows[30:, 11] = 1100
    rows[30:, 8] = np.arange(170)*1100/30
    return rows, cars


def labels(rows):
    return imitation._targets(torch.tensor(rows))[2]


class PlayLessons(TestCase):
    def test_personal_touch_masks_contested_misses_and_unknown_first_time(self):
        rows, cars = play()
        cars[30, 2, :2] = 0.
        future = imitation._targets(torch.tensor(rows), infer_air=False)[1]
        # Only the two possible participants have an ambiguous first hit.
        self.assertTrue(future[15, [0, 2], -5:].isnan().all())
        self.assertEqual(future[15, [1, 3], -5].tolist(), [0., 0.])
        # A clean hit soon afterwards proves a touch within the window,
        # but does not settle the earlier contact or its travel.
        rows[35:, 10] = -800.
        future = imitation._targets(torch.tensor(rows), infer_air=False)[1]
        self.assertEqual(future[15, 0, -5], 1.)
        self.assertTrue(future[15, 0, -4:].isnan().all())
        self.assertTrue(future[31, 0, -5:].isfinite().all())

    def test_personal_flight_ends_at_any_followup_without_hiding_ball_motion(self):
        rows, cars = play()
        clean = imitation._targets(torch.tensor(rows), infer_air=False)[1]
        self.assertTrue(clean[15, 0, -5:].isfinite().all())
        for seats in ([2], [1, 2]):
            rows, cars = play()
            cars[35, 0, 0] = 950.
            cars[35, seats, :2] = rows[35, 7:9]
            rows[35:, 10] = -800.
            rows[35:, 7] = -800.*np.arange(len(rows)-35)/30
            future = imitation._targets(torch.tensor(rows), infer_air=False)[1]
            torch.testing.assert_close(future[15, 0, -5:-3], clean[15, 0, -5:-3])
            self.assertTrue(future[15, 0, -3:].isnan().all())
            self.assertLess(future[15, 0, 9], 0.)  # actual ball displacement after 1 s

    def test_declined_worker_growth_keeps_live_games_and_respects_memory_guards(self):
        from league_workers import Round, MemoryPressure
        pool = Mock(lanes=[object(), object()])
        work = Round(pool, 8, list(range(4)), {}, None, None, 1, ())
        with patch("league_workers.league_capacity") as capacity:
            pool.open_lanes.side_effect = [MemoryPressure(), None]
            self.assertEqual(work._lane_limit(), 3)
            self.assertEqual([c.args[0] for c in pool.open_lanes.call_args_list], [4, 3])
            pool.open_lanes.side_effect = MemoryPressure()
            self.assertEqual(work._lane_limit(), 2)
            capacity.assert_called_once_with()
            capacity.side_effect = MemoryPressure()
            with self.assertRaises(MemoryPressure):
                work._lane_limit()
            pool.lanes = []
            with self.assertRaises(MemoryPressure):
                work._lane_limit()
            pool.close.assert_not_called()

    def test_memory_retry_respects_worker_budget_and_keeps_completed_games(self):
        from league_workers import Round, MemoryPressure
        pool = Mock(restarts=0)
        work = Round(pool, 8, list(range(12)), {1: (1, 0)}, None, None, 2, ())
        def capacity(count):
            if count > 3:
                raise MemoryPressure("low commit")
        with patch.object(work, "_play", side_effect=[MemoryPressure(), None]), \
                patch("league_workers.league_capacity", side_effect=capacity):
            work.run()
        self.assertEqual(work.workers, 3)
        self.assertNotIn(1, work.remaining)
        self.assertEqual(pool.restarts, 1)
        with patch.object(work, "_play", side_effect=MemoryPressure()), \
                patch("league_workers.league_capacity", side_effect=MemoryPressure()):
            with self.assertRaises(MemoryPressure):
                work.run()

    def test_race_roles_behind_ball_and_actual_post_contact_travel(self):
        for size in (1, 2, 3):
            rows, _ = play(size)
            data = labels(rows)
            self.assertEqual(data.shape, (200, size*2, plays.LABELS+plays.WIDTH))
            self.assertEqual(data[..., 1:4].sum((0, 1)).tolist(), [30, 1, 1])
            y = data[..., plays.LABELS:]
            self.assertEqual(y[0, 0, 12], .5)
            self.assertGreater(y[0, 0, 14], 0.)
            self.assertTrue(y[0, 1:, 13:17].isnan().all())
            roles = y[0, :, plays.REGRESSION:plays.REGRESSION+3]
            self.assertEqual(roles[0].tolist(), [1., 0., 0.])
            if size > 1:
                self.assertEqual(roles[1].tolist(), [0., 1., 0.])
            self.assertEqual(roles[size].tolist(), [0., 0., 1.])
            self.assertEqual(y[0, 0, plays.REGRESSION+3], 1.)  # active approach
            self.assertTrue(y[-1].isnan().all())

    def test_mirroring_preserves_team_relative_contact_consequences(self):
        rows, cars = play(2)
        a = labels(rows)
        rows[:, [7, 8, 10, 11]] *= -1
        cars[..., [0, 1, 3, 4]] *= -1
        cars[..., 8:10] = [1., 0.]
        cars[:] = np.roll(cars, 2, axis=1)
        b = labels(rows)
        torch.testing.assert_close(a, b.roll(2, 1), equal_nan=True)

    def test_no_credit_for_contest_rebound_cut_or_followup_from_different_car(self):
        for scenario in ("contest", "rebound", "cut", "rival", "mate"):
            rows, cars = play()
            if scenario == "contest":
                cars[30, 2, :2] = 0.
            elif scenario == "rebound":
                rows[30:, 11] = 0.
                rows[:30, 12], rows[30:, 12] = -500., 390.
            elif scenario == "cut":
                rows[34:, 2] = 1
            else:
                cars[35, 0, 0] = 950
                cars[35, 1 if scenario=="mate" else 2, :2] = rows[35, 7:9]
                rows[35:, 10] = -800.
            data = labels(rows)
            self.assertFalse(data[30, 0, 3])
            self.assertTrue(data[0, 0, plays.LABELS+13:plays.LABELS+17].isnan().all())
            if scenario in ("contest", "rebound"):
                self.assertFalse(data[30, 0, 2])
            if scenario in ("rival", "mate"):
                self.assertEqual(data[0, 0, -2], float(scenario == "mate"))
            else:
                self.assertTrue(data[0, 0, -2].isnan())

    def test_controls_and_past_do_not_see_target_changes(self):
        rows, cars = play()
        a = imitation.lesson(rows, "ssl", "cpu")
        cars[24:, 0, 0] = 1800
        rows[30:, 11] = -900
        b = imitation.lesson(rows, "ssl", "cpu")
        torch.testing.assert_close(a.x[:24*4], b.x[:24*4])
        self.assertTrue(a.play[0, 1])
        self.assertFalse(b.play[0, 1])
        self.assertFalse(a.play[1*4+1, 0])
        self.assertLess(a.play[1*4+1, plays.PRIORITY], a.play[0, plays.PRIORITY])
        self.assertTrue((a.play[:, plays.PRIORITY] > 0).all())
        self.assertTrue((a.weight == .95).all())

    def test_tactical_head_changes_driver_and_migrates_existing_moments(self):
        data = imitation.lesson(play()[0], "pro", "cpu")
        model = DirectLearner("cpu")
        learner = imitation.Imitation(model)
        learner.fit(data, 1)
        saved = deepcopy(learner.state())
        old = deepcopy(saved)
        del old["playHead"]
        for i in range(2):
            del old["optimizer"]["state"][old["optimizer"]["param_groups"][0]["params"].pop()]
        restored = imitation.Imitation(model, old)
        for p in list(model.model.parameters()):
            torch.testing.assert_close(restored.optimizer.state[p]["exp_avg"],
                                       learner.optimizer.state[p]["exp_avg"])
        self.assertFalse(restored.play_head.weight.any())
        again = imitation.Imitation(model, saved)
        self.assertTrue(again.play_head.weight.any())
        self.assertEqual(len(set(again.params)), len(again.optimizer.param_groups[0]["params"]))
        # Isolate the path from tactical supervision to deployed features.
        hidden = again.trunk(data.x)
        loss = plays.objective(again.play_head(hidden), data.play[:, plays.LABELS:]).mean()
        grad, = torch.autograd.grad(loss, model.model[0].weight)
        self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)
        self.assertTrue(plays.objective(again.play_head(hidden),
                        torch.full_like(data.play[:, plays.LABELS:], torch.nan)).eq(0.).all())

    @patch.object(replay, "READER", Path(__file__))
    def test_counts_once_through_overtime_two_passes_duplicates_and_resume(self):
        t = training()
        school = replay.ReplaySchool(t)
        rows = play()[0]
        school.reader = archive([(k*64, rows) for k in "01123"])
        with patch.object(replay, "MAX_ROWS", 168):
            school.step(t)
        counts = school.plays
        self.assertEqual(counts["examples"], len(rows)*4)
        self.assertEqual(counts["setups"], 30)
        self.assertEqual(counts["outcomes"], 1)
        self.assertEqual(school.study["passes"], 2)
        again = replay.ReplaySchool(t, school.state(t.report["replayWaves"]))
        self.assertEqual(again.plays, counts)
        self.assertFalse(again.panel())

    def test_independent_evidence_never_changes_champion_or_reuses_a_score(self):
        pool, future = Mock(), Future()
        pool.submit_slice.return_value = future
        school = SimpleNamespace(panel=lambda: [1,2], starting_driver=lambda: None,
                                 plays={"since": 21}, study={"since": 17})
        report = dict(championUpdate=4, replayStudy=dict(playStudy=school.plays, since=17))
        benchmarks = Benchmarks(pool)
        with patch("competitive_checks.driver", return_value=None):
            benchmarks.start_execution(school, dict(update=21), 2)
            pool.submit_slice.assert_not_called()
            benchmarks.start_execution(school, dict(update=30), 2)
            benchmarks.start_execution(school, dict(update=30), 2)
        future.set_result((1, dict(attempts=2, candidate=dict(contacts=1, directions=1),
                                   baseline=dict(contacts=0, directions=0))))
        benchmarks.poll(report)
        self.assertEqual(report["championUpdate"], 4)
        self.assertEqual(school.plays["execution"]["candidateUpdate"], 30)
        self.assertEqual(school.plays["execution"]["baselineUpdate"], 17)
        benchmarks.start_execution(school, dict(update=30), 2)
        pool.submit_slice.assert_called_once()
