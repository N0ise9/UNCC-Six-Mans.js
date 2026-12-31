"""Fairness, checkpoint and physical training checks for the design search."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import league_design as design
import league_design_check as check
import league_design_lessons as lessons
import league_design_sim as sim
import league_search as search
from match_freedom import INPUTS, PRESSES, DirectLearner
from tests.league.neural_league_replay_features_test import game


class DesignLessons(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(700)

    def test_long_game_chunks_preserve_midpoint_cadence_without_duplicate_training(self):
        f, _ = game(3, 5113)
        f[1831:, 0] += .02
        _, expected = lessons._timing(f)
        actual, trained = [], []
        for first, start, stop in lessons.spans(f, 1077):
            _, local = lessons._timing(f[first:stop+150])
            actual.extend(i+first for i in local if start <= i+first < stop)
            trained.extend(range(start, stop))
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(trained, list(range(len(f))))

    def test_device_history_matches_native_tick_ownership_with_cuts(self):
        f, _ = game(2, 361)
        f[117:, 0] += .25
        f[260:, 0] -= .1
        f[300:, 5] += 1
        reset, main = lessons._timing(f)
        owner = np.searchsorted(main, np.arange(len(f)), side="right")-1
        first = np.maximum.accumulate(np.where(reset[main], np.arange(len(main)), 0))
        prior = owner[:, None]-np.arange(6, 0, -1)
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                data = next(lessons.batches(f, device))
                x = data.x.cpu().view(len(f), 4, -1)
                expected = design.motion(x)[main[prior.clip(min=0)]]
                expected *= torch.tensor(prior >= first[owner, None])[:, :, None, None]
                torch.testing.assert_close(data.history.cpu(), expected.transpose(1, 2).flatten(0, 1),
                                           rtol=0., atol=0.)

    def test_main_and_midpoint_share_causal_per_player_history(self):
        x = torch.zeros((12, 2, INPUTS))
        x[:, :, 0] = torch.arange(1, 13)[:, None]*torch.tensor([1, -1])
        split = np.isin(np.arange(12), [0, 8])
        h = lessons.window(x, split, np.arange(0, 12, 2))
        self.assertEqual(h[6, 1, :, 0].tolist(), [0., 0., 0., -1., -3., -5.])
        torch.testing.assert_close(h[6], h[7])
        self.assertFalse(h[8:10].any())
        self.assertEqual(h[10, 0, :, -1].sum(), 1.)

    def test_boost_history_is_the_command_at_the_end_of_the_previous_burn(self):
        f, raw = game(1, 36)
        raw[..., 17] = np.arange(36)[:, None]%2
        data = next(lessons.batches(f, "cpu"))
        self.assertEqual(data.x[8, -11], 0)
        self.assertEqual(data.actions[8, 6], 1)
        self.assertTrue(data.actions[34, 6].isnan())
        self.assertFalse(data.x[36, -11])
        raw[5:, :, 17] = 0.
        altered = next(lessons.batches(f, "cpu"))
        torch.testing.assert_close(altered.x[:10], data.x[:10])
        self.assertEqual(altered.actions[8, 6], 0)

    def test_saturated_wrong_pitch_has_a_corrective_gradient_and_missing_has_none(self):
        raw = torch.zeros(32, 14)
        raw[:, 2] = 20.
        raw.requires_grad_(True)
        target = torch.full((32, 8), torch.nan)
        target[0, 2] = -1.
        loss = lessons.control_loss(raw, target, torch.tensor(PRESSES)).sum()
        loss.backward()
        self.assertGreater(raw.grad[0, 2].item(), .1)
        self.assertFalse(raw.grad[1:].any())

    def test_same_examples_all_designs_and_exact_student_roundtrip(self):
        teacher = DirectLearner("cpu").model.requires_grad_(False)
        teacher.bias_offset = torch.tensor(PRESSES)
        data = next(lessons.batches(game(2, 49)[0], "cpu"))
        students = {n: lessons.Student(n, "cpu") for n in design.NAMES}
        old = {n: s.model.actor.weight.clone() for n, s in students.items()}
        before = data.x.clone()
        losses = lessons.teach(students, data, "pro", teacher, dict.fromkeys(students, 0))
        self.assertEqual(set(losses), set(design.NAMES))
        torch.testing.assert_close(before, data.x)
        for name, student in students.items():
            self.assertFalse(torch.equal(old[name], student.model.actor.weight))
            item = student.validation.measure(student.model, data, student.bias)
            student.validation.rows.append(item.tolist())
            with TemporaryDirectory() as folder:
                path = Path(folder)/"student.pt"
                search.save(path, dict(state=student.state(), metrics=student.validation.result()))
                loaded = search.restore(path)
            other = lessons.Student(name, "cpu", loaded["state"])
            self.assertEqual(other.validation.result(), loaded["metrics"])
            for p, q in zip(student.params, other.params, strict=True):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            self.assertEqual(len(student.optimizer.state), len(other.optimizer.state))

    def test_joint_log_probability_uses_same_noise_and_pressed_combination(self):
        student = lessons.Student("joint", "cpu")
        x = torch.randn(128, INPUTS)
        h = torch.zeros(128, 6, 32)
        actual, old, _ = sim.distribution(student.model, student.bias, x, h)
        _, repeated, _ = sim.distribution(student.model, student.bias, x, h, actual)
        torch.testing.assert_close(repeated, old)
        self.assertGreater(actual[:, -3:].unique(dim=0).shape[0], 1)

    def test_goal_boundary_cannot_borrow_next_goal_or_bootstrap(self):
        def step(earned, end):
            return SimpleNamespace(terminal=torch.tensor([end]), active=torch.tensor([True]),
                                   value=torch.zeros(1), earned=torch.tensor([float(earned)]))
        a = sim.advantage([step(4, True), step(-3, False)], torch.ones(1))
        torch.testing.assert_close(a, torch.tensor([4., -3.+.992]))

    def test_replay_resets_require_grounded_separated_cars_and_known_fuel(self):
        f, cars = game(1, 160)
        cars[:, :, 0] = np.array([-1000, 1000])
        state, clock = sim.starts(f, 16, 11, "cpu")
        self.assertEqual(state.shape, (16, 47))
        self.assertEqual(len(clock), len(clock.unique(dim=0)))
        cars[:, 1, :3] = cars[:, 0, :3]
        self.assertIsNone(sim.starts(f, 16, 11, "cpu"))
        cars[:, 1, 0] = 1000
        cars[:, 1, 13] = np.nan
        self.assertIsNone(sim.starts(f, 16, 11, "cpu"))
        cars[:, 1, 13] = 57.
        cars[:, 0, 2] = 250.
        self.assertIsNone(sim.starts(f, 16, 11, "cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA simulation")
    def test_simulator_gradients_and_optimizer_resume(self):
        from gpu_fields import LIBRARY
        if not LIBRARY.is_file():
            self.skipTest("Native simulator unavailable")
        f, cars = game(1, 160)
        cars[:, :, 0] = np.array([-1050, 1150])
        students = {name: lessons.Student(name, "cuda") for name in ("gru", "joint")}
        old = {name: s.model.actor.weight.clone() for name, s in students.items()}
        practice = sim.Practice()
        try:
            counts = practice.practice(students, f, 23, count=8, ticks=8)
        finally:
            practice.close()
        for name, student in students.items():
            self.assertGreater(counts[name], 0)
            self.assertFalse(torch.equal(student.model.actor.weight, old[name]))
            self.assertTrue(student.model.actor.weight.isfinite().all())
            self.assertTrue(student.ppo.state)


class DesignSearch(unittest.TestCase):
    def test_cursor_wrap_and_resume_never_reuses_a_duplicate_or_holdout(self):
        def read(home, cursor, seen, workers):
            for i in range(cursor["index"], 5):
                key = ["0", "b", "b", "c", "d"][i]*64
                yield dict(index=i+1, total=5, signature="a"), key, "ssl", i
        with patch.object(search.replay, "decoded", read):
            start = dict(signature="a", total=5, index=2)
            info = dict(epoch=1, skipped=0)
            first = search.Corpus(None, info, start)
            self.assertEqual(first.next()[0], 2)
            first.close()
            second = search.Corpus(None, info, start, first.state())
            self.assertEqual(second.next()[0], 3)
            self.assertEqual(second.next()[0], 4)
            self.assertIsNone(second.next())
            self.assertEqual(second.next(), (0, "ssl", True))
            self.assertIsNone(second.next())
            self.assertEqual((info["epoch"], info["index"], info["skipped"]), (2, 0, 1))
            self.assertEqual(second.next()[0], 2)
            second.close()

    def test_identical_draws_and_equal_budgets_before_selection(self):
        jobs = check.plan(12, 2)
        self.assertEqual(jobs, check.plan(12, 2))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({j[1] for j in jobs}), 6)
        self.assertTrue(all(a[:2] == b[:2] and a[2] != b[2] for a,b in zip(jobs[::2], jobs[1::2])))
        rows = []
        for i in range(6):
            scores = {j: (int(j <= i), 0) for j in range(len(jobs))}
            rows.append(dict(name=str(i), active=True, params=i, match=check.results(scores, jobs),
                             drills=dict(defense=24-i, recovery=8, approaches=60)))
        bad = deepcopy(rows)
        bad[2]["match"]["games"] = 11
        with self.assertRaises(ValueError):
            check.select(bad, 3)
        best, ranking = check.select(rows, 3)
        self.assertEqual(best, "5")
        self.assertEqual(sum(row["active"] for row in rows), 3)
        self.assertEqual(len(ranking), 6)

    def test_search_leader_does_not_become_champion_without_independent_exam(self):
        t = search.Search(Path("."), 1)
        t.s = dict(cycle=1, incumbent="motion", champion=123, stage="assessment")
        t.champion = dict(update=123)
        t.ledger = []
        t.rows = {"motion": {}}
        t.test = search.league_exam.begin(dict(update=270),t.champion, seed=1000)
        t.test["scores"] = dict.fromkeys(range(72), (0, 1))
        t.test["done"] = True
        t.pool = None
        with patch.object(t, "save"), patch.object(t, "publish"), patch.object(t, "promote") as promote:
            t.confirmation()
            promote.assert_not_called()
        self.assertEqual(t.champion["update"], 123)
        self.assertEqual(t.s["stage"], "practice")
        self.assertEqual(t.s["target"], search.CONTINUE)


class SearchRounds(unittest.TestCase):
    """Real search checkpoints and league scoring, with no CUDA or worker processes."""

    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.home/"competitive/league"
        self.folder.mkdir(parents=True)
        for task in ("academy", "match", "competitive"):
            (self.home/task).mkdir(exist_ok=True)
            (self.home/task/"enabled").touch()
        (self.folder/search.ENABLED).touch()
        self.base = self.folder/search.replay.REPLAY_FILE
        search.save(self.base, dict(report=dict(league=True, updates=100, parentGeneration=7, academy={}),
                                    school=dict(cursor=None, imitation=dict(candidate={})),
                                    champion=dict(update=52)))
        self.original = self.base.read_bytes()
        (self.folder/"champion.pt").write_bytes(b"legacy")
        # Isolate hardware checks while exercising Search.open, save and restore.
        runtime = self.enterContext(patch.object(search, "torch", wraps=torch))
        runtime.cuda.is_available.return_value = True
        runtime.cuda.mem_get_info.return_value = (8*2**30, 16*2**30)
        runtime.cuda.get_device_name.return_value = "test"
        runtime.cuda.max_memory_allocated.return_value = 0
        runtime.cuda.get_rng_state.return_value = torch.zeros(1, dtype=torch.uint8)
        runtime.cuda.set_rng_state.return_value = runtime.cuda.empty_cache.return_value = None
        runtime.as_tensor.return_value = runtime.manual_seed.return_value = None
        self.enterContext(patch("gpu_fields._load", return_value=SimpleNamespace(norm_load_device=True)))
        self.enterContext(patch("neural_sparring.available", return_value=True))
        self.enterContext(patch.object(search.replay, "prepare_reader"))
        self.enterContext(patch.object(search, "league_capacity"))
        self.enterContext(patch.object(search, "DirectLearner"))
        inverse = self.enterContext(patch.object(search, "Inverse"))
        inverse.fit.return_value = inverse.restore.return_value = SimpleNamespace(
            enabled=False, report={}, state=lambda: {})

        def student(name, device, saved):
            model = SimpleNamespace(name=name, parameters=lambda: ())
            return SimpleNamespace(model=model, validation=lessons.Accuracy(), state=lambda: dict(name=name))

        def freeze(model, update, template, champion, probe):
            return dict(update=update, design=model.name, handoff=dict(latencyMs=.1))

        self.enterContext(patch.object(search, "Student", student))
        self.enterContext(patch.object(check, "freeze", freeze))
        self.drills = self.enterContext(patch.object(check, "drills"))
        self.drills.side_effect = lambda packet: dict(defense=self.drills.call_count, recovery=5, approaches=10)
        self.publish = self.enterContext(patch("league_live.publish_design"))

    def ready(self):
        t = search.Search(self.home, 1)
        t.open()
        self.addCleanup(t.pool.close)
        t.s.update(validation=1, simulations=1)
        return t

    def round(self, t):
        t.s["waves"] = t.s["target"]
        t.s["trained"] += t.s["waves"]
        t.practice()

    def test_changed_legacy_source_cannot_overwrite_saved_trial(self):
        t = self.ready()
        self.round(t)
        checkpoint = t.file.read_bytes()
        search.save(self.base, dict(search.restore(self.base), modified=True))
        with self.assertRaisesRegex(ValueError, "different league checkpoint"):
            self.ready()
        self.assertEqual(t.file.read_bytes(), checkpoint)

    def test_throughput_counts_only_training_and_includes_idle_time(self):
        t = self.ready()
        t.measure_pace(0., "learning")
        t.s.update(trained=20, validation=100, skipped=5)
        t.measure_pace(45., "learning")
        self.assertNotIn("trainingPerMinute", t.s)
        t.measure_pace(60., "learning")
        self.assertEqual(t.s["trainingPerMinute"], 20)
        t.measure_pace(120., "learning")
        self.assertEqual(t.s["trainingPerMinute"], 0)
        t.measure_pace(120., "paused")
        self.assertNotIn("trainingPerMinute", t.s)

    def test_overlapping_exam_keeps_frozen_driver_and_resumes_partial_block(self):
        t = self.ready()
        for name, row in t.rows.items():
            row["active"] = name == "motion"
        t.s.update(incumbent="motion", rung=3, waves=search.CONTINUE, trained=9000)
        t.practice()
        self.assertEqual((t.s["stage"], t.s["waves"], t.s["parallel"]), ("confirmation", 0, True))
        frozen = deepcopy(t.test["candidate"])
        def one():
            t.s["trained"] += 1
            t.s["waves"] += 1
            t.rows["motion"]["updates"] += 1

        # Replace only the worker processes. Real confirmation driver and
        # trainer poll, pause and resume around a completed source game.
        paused = t.root/"paused"
        class Exam:
            future = None
            def schedule(self, state, count):
                self.future = True
            def poll(self, state, wait=False):
                self.future = None
                state["scores"][0] = (0, 1)
                return True
            def close(self):
                pass
        def pause_after_one():
            one()
            paused.touch()
        with (patch.object(search.league_exam, "Examiner", return_value=Exam()),
              patch.object(t, "study_one", side_effect=pause_after_one)):
            t.confirmation()
        paused.unlink()
        t = self.ready()
        self.assertEqual((t.s["trained"], t.s["waves"], t.s["games"]), (9001, 1, 1))
        self.assertEqual(t.test["candidate"], frozen)
        self.assertEqual(t.test["champion"]["update"], 52)
        t.s.update(waves=search.CONTINUE-1)
        with patch.object(t, "study_one", side_effect=one):
            self.assertTrue(t.advance_during_review())
            self.assertFalse(t.advance_during_review())
            self.assertEqual(t.test["candidate"], frozen)
        t.test.update(scores=dict.fromkeys(range(search.league_exam.TOTAL), (0, 1)), done=True)
        t.confirmation()
        self.assertEqual((t.s["waves"], t.s["stage"]), (search.CONTINUE, "practice"))
        self.assertNotIn("parallel", t.s)
        self.assertEqual(t.ledger[-1]["overlap"], search.CONTINUE)
        with patch.object(t, "study_one") as consume:
            t.practice()
            consume.assert_not_called()
        self.assertGreater(t.test["candidate"]["update"], frozen["update"])
        self.publish.assert_not_called()

    def test_serial_review_upgrade_and_final_cycle_boundary(self):
        t = self.ready()
        t.s.update(incumbent="joint", stage="confirmation", reviews=search.REVISIT-1,
                   waves=search.CONTINUE)
        t.prepare_overlap()
        self.assertFalse(t.advance_during_review())
        self.assertEqual(t.s["waves"], 0)
        t.test = search.league_exam.begin(dict(update=75), t.champion)
        t.test.update(scores=dict.fromkeys(range(search.league_exam.TOTAL), (0, 1)), done=True)
        t.confirmation()
        self.assertEqual((t.s["cycle"], t.s["waves"], t.s["target"]), (2, 0, search.RUNGS[0][0]))
        self.assertEqual(len(t.active()), 6)

    def test_resume_partial_draw_then_confirm_promote_and_retain(self):
        t = self.ready()
        self.round(t)
        paused = t.root/"paused"

        def interrupt(home, pool, capacity, jobs, candidate, champion, scores, stopping, record):
            scores[0] = (0, 1)
            record(True)
            paused.touch()

        with patch.object(check, "compare", interrupt):
            t.assess()
        self.assertEqual(t.s["games"], 1)
        paused.unlink()
        resumed = self.ready()
        self.assertEqual(resumed.trial, t.trial)
        t = resumed

        def matches(home, pool, capacity, jobs, candidate, champion, scores, stopping, record):
            self.assertEqual(jobs, expected)
            wins = design.NAMES.index(candidate["design"])
            scores.update({i: (1, 0) if i < wins else (0, 1) for i in range(len(scores), len(jobs))})
            record(True)

        for rung, (_, pairs, remaining) in enumerate(search.RUNGS, 1):
            if rung > 1:
                self.round(t)
            expected = check.plan(t.trial["seed"], pairs)
            self.assertEqual(t.s["planned"], len(expected)*len(t.active()))
            with patch.object(check, "compare", matches):
                t.assess()
            self.assertEqual(list(t.active()), list(design.NAMES[-remaining:]))
            self.assertEqual(t.s["stage"], "practice" if remaining > 1 else "confirmation")
            self.publish.assert_not_called()
        self.assertEqual(self.drills.call_count, 6+3+2)
        self.assertEqual(t.test["scores"], {})
        self.assertEqual(t.test["champion"]["update"], 52)
        self.assertIsNone(t.rows["joint"]["match"])
        # Supply separate scores to the genuine league decision rule.
        exam = search.league_exam
        for i, job in enumerate(exam._plan(t.test["seed"], True)):
            t.test["scores"][i] = (1, 0) if job[-1] == "headToHead" else (0, 1)
        t.test["done"] = True
        promoted = t.test["candidate"]
        t.confirmation()
        self.publish.assert_called_once_with(self.folder, promoted, 7, {})
        archive = self.folder/"champions"/f"design-{promoted['update']}.pt"
        self.assertEqual(search.restore(archive), promoted)
        self.assertEqual(search.restore(t.file)["champion"], promoted)
        for review in range(1, search.REVISIT):
            self.assertEqual(t.s["target"], search.CONTINUE)
            self.round(t)
            self.assertEqual(t.rows["joint"]["drills"]["defense"], 11+review)
            self.assertGreater(t.test["candidate"]["update"], promoted["update"])
            self.assertEqual(t.test["champion"], promoted)
            t.test.update(scores=dict.fromkeys(range(exam.TOTAL), (0, 1)), done=True)
            t.confirmation()
            self.assertEqual(t.champion, promoted)
        self.assertEqual((t.s["cycle"], t.s["rung"], list(t.active())), (2, 1, list(design.NAMES)))
        self.assertEqual(search.restore(archive), promoted)
        self.publish.assert_called_once()
        self.assertEqual(self.base.read_bytes(), self.original)
        self.assertEqual((self.folder/"champion.pt").read_bytes(), b"legacy")


if __name__ == "__main__":
    unittest.main()
