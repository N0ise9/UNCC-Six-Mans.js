"""Exercise the real Academy pipeline without opening or modifying live checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import academy_mechanics as training
import academy_recall
from academy_curriculum import (correcting, lesson, note_retest, practice_progress, readiness_due,
                                record_readiness, tighten)
from academy_model import Driver
from academy_suite import ORDER, curriculum, roadmap
from neural_watch import SKILLS


def mark(count, budget, missed=0):
    size = count // 3
    return dict(passed=count-missed, total=count, timeBudget=budget,
                proficiency=dict.fromkeys(("completion", "precision", "speed", "efficiency", "stability"),
                                          count - missed),
                groups={key: [size - (missed if i == 0 else 0), size]
                        for i, key in enumerate(("standard", "varied", "pressure"))},
                miss=.6, p95=1., worst=1.5, seconds=1., qualified=not missed)


class SuiteTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "enabled").touch()
        self.trainer = training.Mechanics(self.folder, 1234, Driver(precision=True), 98, workers=1)

    def test_every_drill_has_a_metric_and_randomized_progression(self):
        self.assertEqual(set(ORDER[1:]), set(SKILLS))
        self.assertEqual(len(ORDER), len(set(ORDER)))
        self.assertEqual(roadmap(ORDER[-1], True)["completed"], list(ORDER))
        for i, key in enumerate(ORDER):
            spec = curriculum(key)
            self.assertEqual(roadmap(key)["completed"], list(ORDER[:i]))
            self.assertEqual(len(spec.levels), 7)
            self.assertEqual(spec.levels[-1].radius, 2)
            self.assertEqual((spec.levels[-1].overall, spec.levels[-1].direction), (.98, .98))
            for level in range(1, 8):
                stage = lesson(level, standards=spec.levels)
                prior = stage["practiceRadius"]
                tighten(stage, 1, spec.levels)
                self.assertLess(stage["practiceRadius"], prior)
                reward = spec.rewards(stage, completed=[True], error=[1.],
                                      speed=[1.], efficiency=[1.], stability=[1.])
                self.assertGreater(reward.total[0], .4)
            if key != "driving":
                cases = list(training.cases(key, 123, 300, 7, None))
                self.assertEqual(len(set(cases)), 300)
                self.assertEqual({args[1] for _, args in cases},
                                 {2, 3} if key == "joint_pass" else {1, 2, 3})
                self.assertIn(1., [args[3] for _, args in cases])

    def test_a_close_failure_a_late_result_and_a_wide_hit_are_all_misses(self):
        skill = curriculum("ground")
        valid = dict(error=1., seconds=2., success=True, efficiency=.7, stability=.8, progress=1.)
        result, reward = training.measures(skill, dict(level=7, practiceRadius=2.),
                                          [valid, dict(valid, success=False), dict(valid, seconds=5.01),
                                           dict(valid, error=2.01), valid, valid])
        self.assertEqual(result["passed"], 3)
        self.assertEqual(result["proficiency"], dict(completion=5, precision=4, speed=4, efficiency=5, stability=5))
        self.assertTrue((reward.total[1:4] <= .1).all())
        self.assertGreater(reward.total[0], .4)
        _, inactive = training.measures(skill, dict(level=7, practiceRadius=2.),
                                        [dict(valid, success=False, progress=0., error=0.)])
        self.assertEqual(inactive.total[0], 0.)

    def test_car_control_teacher_finishes_turns_on_both_sides_before_contact(self):
        skill = curriculum("car_control")
        spec = skill.levels[2]
        starts = training.cases("car_control", 912827, 36, 3, None)
        rows = [training.episode(*args) for _, args in starts]
        self.assertEqual({row["actions"][0, 1] for row in rows}, {0, 2})
        # A late steering correction can look accurate but leave the car
        # spinning at impact. Require the native maneuver as well as aim.
        result, _ = training.measures(skill, dict(level=3, practiceRadius=spec.radius), rows)
        self.assertTrue(skill.passes(result, len(rows), spec, skill.deadline))
        self.assertLess(result["p95"], 4.)
        self.assertLessEqual(result["seconds"], 1.4)

    def test_perfect_precision_cannot_cover_a_slow_or_wasteful_attempt(self):
        for key in ORDER[1:]:
            skill = curriculum(key)
            valid = dict(error=0., seconds=skill.deadline, success=True, efficiency=.5, stability=.5, progress=1.)
            starts = [valid, dict(valid, seconds=skill.deadline/2), dict(valid, seconds=skill.deadline+.001),
                      dict(valid, efficiency=.49), dict(valid, stability=.49), valid]
            with self.subTest(skill=key):
                final, reward = training.measures(skill, dict(level=7, practiceRadius=2.), starts)
                self.assertEqual(final["passed"], 3)
                self.assertEqual(final["proficiency"],
                                 dict(completion=6, precision=6, speed=5, efficiency=5, stability=5))
                self.assertTrue(all(row == [1, 2] for row in final["groups"].values()))
                self.assertAlmostEqual(reward.components["speed"][0], .12)
                self.assertGreater(reward.components["speed"][1], reward.components["speed"][0])
                for component in ("completion", "speed", "stability"):
                    np.testing.assert_array_equal(reward.components[component][2:5], 0.)
                early, _ = training.measures(skill, dict(level=1, practiceRadius=2.), starts)
                self.assertEqual(early["passed"], 5)

    def test_mechanic_pass_rate_counts_only_joint_successes_in_each_group(self):
        skill = curriculum("ground")
        stage = dict(level=7, practiceRadius=2.)
        valid = dict(error=1., seconds=1., success=True, efficiency=.7, stability=.8, progress=1.)
        trials = [valid] * 300
        trials[:3] = [dict(valid, seconds=skill.deadline+.1)] * 3
        trials[3:6] = [dict(valid, stability=.2)] * 3
        result, _ = training.measures(skill, stage, trials)
        self.assertEqual(result["passed"], 294)
        self.assertTrue(skill.passes(result, 300, skill.levels[-1], skill.deadline))
        trials[6] = dict(valid, efficiency=.25)
        result, _ = training.measures(skill, stage, trials)
        self.assertTrue(all(n >= 294 for n in result["proficiency"].values()))
        self.assertEqual(result["passed"], 293)
        self.assertFalse(skill.passes(result, 300, skill.levels[-1], skill.deadline))

    def test_verified_boost_flight_spin_and_team_examples_meet_the_motion_limits(self):
        for key in ("boost", "fast_aerial", "air_dribble", "double_touch", "stall", "joint_pass"):
            with self.subTest(skill=key):
                example = training.episode(key, 2 if key == "joint_pass" else 1, 0, 0.)
                score, _ = training.measures(curriculum(key), dict(level=7, practiceRadius=2.), [example])
                self.assertEqual(score["passed"], 1)

    def test_restore_rechecks_unfinished_legacy_scores_with_saved_weights(self):
        trainer = self.trainer
        trainer.begin("speed")
        tighten(trainer.stage, 37, trainer.skill.levels)
        score = mark(300, trainer.skill.deadline)
        del score["proficiency"]
        trainer.report.update(current=score, blind=dict(total=300, passed=0), exams=[score])
        trainer.checkpoint()
        trainer.restore(trainer.path)
        self.assertEqual(trainer.stage["successes"], 37)
        self.assertFalse(trainer.report["exams"])
        self.assertNotIn("current", trainer.report)
        with patch.object(trainer, "evaluate", side_effect=[dict(total=300, passed=0),
                                                            mark(300, trainer.skill.deadline)]) as verify:
            trainer.prepare()
        self.assertEqual(verify.call_count, 2)
        self.assertIn("proficiency", trainer.report["current"])

    def test_race_revisions_refresh_open_assessments_once_without_forgetting_prior_work(self):
        for key, field in (("speed", "speedCourse"), ("pathing", "pathingCourse"),
                           ("powerslide", "powerslideCourse"), ("wave_dash", "waveDashCourse"),
                           ("speed_flip", "speedFlipCourse"), ("kickoff", "kickoffCourse"),
                           ("boost", "boostCourse"), ("small_pads", "smallPadsCourse"),
                           ("pacing", "pacingCourse"), ("control", "controlCourse"),
                           ("catch", "catchCourse"), ("ground_dribble", "groundDribbleCourse"),
                           ("bounce_dribble", "bounceDribbleCourse"), ("ground", "groundShootingCourse"),
                           ("direction", "hitDirectionCourse"), ("placement", "placementCourse"),
                           ("pass_play", "approachCourse"), ("joint_pass", "coordinatedCourse")):
            with self.subTest(key=key):
                self._check_race_revision(key, field)

    def test_legacy_air_bump_restarts_only_that_course_once_after_interrupted_publish(self):
        trainer = self.trainer
        trainer.begin("air_bump")
        original = trainer.path
        trainer.report.pop("airBumpCourse")
        trainer.stage = lesson(5, [dict(level=i) for i in range(1, 5)], trainer.skill.levels)
        tighten(trainer.stage, 6921, trainer.skill.levels)
        score = mark(300, trainer.skill.deadline)
        trainer.report.update(generation=121, curriculum=trainer.stage, attempts=9800, exams=[score],
                              best=score, current=score, history=[score])
        trainer.optimizer.param_groups[0]["lr"] = .0001
        with torch.no_grad():
            trainer.model.net[0].weight.fill_(.25)
        trainer.checkpoint()
        for name in ("best.pt", "level-1.pt", "level-2.pt", "level-3.pt", "level-4.pt"):
            original.with_name(name).write_bytes(b"previous course")
        previous = {p: p.read_bytes() for p in original.parent.glob("*.pt")}
        certificates = {k: object() for k in ORDER[1:ORDER.index("air_bump")]}
        trainer.model.certificates = certificates.copy()
        with torch.no_grad():
            trainer.model.net[0].weight.zero_()
        with patch.object(training, "save", side_effect=OSError("interrupted")), self.assertRaises(OSError):
            trainer.begin("air_bump")
        revised = trainer.path
        self.assertNotEqual(revised.parent, original.parent)
        self.assertFalse(revised.exists())
        trainer.begin("air_bump")
        self.assertEqual(trainer.path, revised)
        self.assertEqual(trainer.report["airBumpCourse"], 2)
        self.assertEqual(trainer.stage, lesson(standards=trainer.skill.levels))
        self.assertEqual(trainer.report["attempts"], 0)
        self.assertFalse(trainer.report["history"] or trainer.report["exams"])
        for field in ("current", "best", "lastExam"):
            self.assertNotIn(field, trainer.report)
        self.assertEqual((trainer.generation, trainer.report["generation"]), (121, 121))
        self.assertEqual(trainer.optimizer.param_groups[0]["lr"], .0001)
        self.assertTrue(torch.all(trainer.model.net[0].weight == .25))
        self.assertEqual(trainer.model.certificates, certificates)
        self.assertEqual(trainer.report["suite"]["completed"], list(ORDER[:ORDER.index("air_bump")]))
        tighten(trainer.stage, 37, trainer.skill.levels)
        trainer.checkpoint()
        trainer.begin("air_bump")
        self.assertEqual(trainer.stage["successes"], 37)
        self.assertEqual({p: p.read_bytes() for p in previous}, previous)

    def test_fresh_or_completed_air_bump_keeps_its_original_checkpoint(self):
        trainer = self.trainer
        trainer.begin("air_bump")
        original = trainer.path
        tighten(trainer.stage, 12, trainer.skill.levels)
        trainer.checkpoint()
        trainer.begin("air_bump")
        self.assertEqual(trainer.path, original)
        self.assertEqual(trainer.stage["successes"], 12)
        trainer.report.pop("airBumpCourse")
        trainer.report["curriculum"] = lesson(7, [dict(level=i) for i in range(1, 8)], trainer.skill.levels)
        trainer.checkpoint()
        trainer.begin("air_bump")
        self.assertEqual(trainer.path, original)
        self.assertEqual(len(trainer.stage["cleared"]), 7)

    def _check_race_revision(self, key, field):
        trainer = self.trainer
        trainer.begin(key)
        if key == "pass_play":
            trainer.model.pass_aim.examples.fill_(50)
        tighten(trainer.stage, 41, trainer.skill.levels)
        score = mark(300, trainer.skill.deadline)
        trainer.report.pop(field)
        trainer.report.update(current=score, best=score, bestGeneration=98, developmentGeneration=98,
                              blind=dict(total=300, passed=0), exams=[score], history=[score], examSetbacks=2)
        trainer.stage.update(retention=[score], graduation=[score])
        trainer.checkpoint()
        trainer.restore(trainer.path)
        self.assertEqual(trainer.report[field], training.COURSE_REVISIONS[key][1])
        reearn = key in ("pacing", "ground", "direction", "placement", "pass_play", "joint_pass")
        self.assertEqual(trainer.stage["successes"], 0 if reearn else 41)
        if key == "joint_pass":
            self.assertEqual(trainer.report["priorCoordinatedSuccesses"], 41)
        if key == "pass_play":
            self.assertEqual(trainer.report["priorPassSuccesses"], 41)
            self.assertEqual(trainer.model.pass_aim.examples.tolist(), [50, 0])
            trainer.model.pass_aim.examples[1] = 17
        if key == "pacing":
            self.assertEqual(trainer.report["priorHoldSuccesses"], 41)
        if key == "ground":
            self.assertEqual(trainer.report["priorShotSuccesses"], 41)
        for name in ("current", "best", "bestGeneration", "blind", "developmentGeneration", "examSetbacks"):
            self.assertNotIn(name, trainer.report)
        self.assertEqual(trainer.report["lastExam"]["generation"], 98)
        self.assertFalse(trainer.report["history"] or trainer.report["exams"])
        self.assertFalse(trainer.stage["retention"] or trainer.stage["graduation"])
        trainer.report.update(current=score, developmentGeneration=98)
        trainer.checkpoint()
        trainer.restore(trainer.path)
        self.assertEqual(trainer.report["current"], score)
        if key == "pass_play":
            self.assertEqual(trainer.model.pass_aim.examples.tolist(), [50, 17])

    def test_final_speed_practice_rehearses_short_sprints_without_changing_exam_sampling(self):
        stage = lesson(7, standards=curriculum("speed").levels)
        modes = set()
        for seed in range(40):
            base = list(training.cases("speed", seed, training.PRACTICE, 7, None))
            starts = list(training.practice_cases("speed", seed, stage))
            self.assertEqual(starts, list(training.practice_cases("speed", seed, stage)))
            self.assertEqual([(g, a[:3]) for g, a in base], [(g, a[:3]) for g, a in starts])
            earlier = [row for row, original in zip(starts, base, strict=True) if row != original]
            self.assertEqual([g for g, _ in earlier], [0, 1, 2]*2)
            modes.update(a[1] for _, a in earlier if a[3] < 1/8.8)
            self.assertTrue(all(a[3] >= 6/8.8 for _, a in base))
        self.assertEqual(modes, {1, 2, 3})
        old = lesson(6, standards=curriculum("speed").levels)
        self.assertEqual(list(training.practice_cases("speed", 42, old)),
                         list(training.cases("speed", 42, training.PRACTICE, 6, None)))

    def test_only_failed_random_graduation_sets_can_be_replayed(self):
        stage = lesson(7, standards=curriculum("joint_pass").levels)
        stage["graduation"] = [dict(seed="55667788", qualified=True)]
        fresh = list(training.practice_cases("joint_pass", 42, stage))
        self.assertEqual(fresh, list(training.cases("joint_pass", 42, training.PRACTICE, 7, None)))
        stage["graduation"].append(dict(seed="996611", qualified=False))
        retry = list(training.practice_cases("joint_pass", 42, stage))
        self.assertEqual(len(retry), len(fresh))
        self.assertTrue(set(retry[:6]) <= set(training.cases("joint_pass", 996611, 600, 7, 1)))
        self.assertEqual(retry[6:], fresh[:-6])

    def test_corrective_practice_tracks_only_consecutive_misses_at_the_final_standard(self):
        miss = dict(mark(300, 6, 15), level=2, name="Second")
        first = dict(miss, level=1, name="First")
        early = lesson(6)
        note_retest(early, miss, 1)
        note_retest(early, miss, 2)
        self.assertNotIn("retestMiss", early)
        self.assertFalse(correcting(early))
        stage = lesson(7)
        note_retest(stage, first, 1)
        note_retest(stage, miss, 2)
        note_retest(stage, miss, 2)  # Same checkpoint, not a new attempt.
        self.assertFalse(correcting(stage))
        note_retest(stage, dict(miss, qualified=True), 3)
        note_retest(stage, miss, 4)
        self.assertFalse(correcting(stage))
        note_retest(stage, dict(first, qualified=True), 5)
        note_retest(stage, miss, 5)
        self.assertEqual(correcting(stage)["level"], 2)
        practice_progress(stage, 192, 96)
        self.assertFalse(readiness_due(stage))  # Unchanged policy.
        correcting(stage)["changed"] = True
        self.assertTrue(readiness_due(stage))
        record_readiness(stage, mark(300, 6, 15), 13)
        self.assertFalse(readiness_due(stage))
        self.assertEqual(correcting(stage)["practice"], 0)
        with self.assertRaises(ValueError):
            record_readiness(stage, mark(300, 6), 13)

    def test_all_mechanics_rehearse_half_on_fresh_balanced_starts(self):
        for key in ORDER[1:]:
            skill = curriculum(key)
            stage = lesson(7, standards=skill.levels)
            for level in range(1, 7):
                miss = dict(mark(300, skill.deadline, 12), level=level, name=skill.levels[level-1].name)
                note_retest(stage, miss, 1)
                note_retest(stage, miss, 2)
                # At this level difficulty can saturate in the pressure
                # group. The standard group's difficulty identifies the course.
                for seed in (17, 81):
                    rows = list(training.practice_cases(key, seed, stage))
                    self.assertEqual(rows, list(training.practice_cases(key, seed, stage)))
                    self.assertEqual(len(set(rows)), 24)
                    self.assertEqual([g for g, _ in rows], [0, 1, 2]*8)
                    courses = [int(args[3]*8.8) + 1 for _, args in rows[::3]]
                    self.assertEqual((courses.count(level), courses.count(7)), (4, 2))
                    self.assertEqual({args[1] for i, (_, args) in enumerate(rows[::3]) if courses[i] == level},
                                     {2, 3} if key == "joint_pass" else {1, 2, 3})
                    self.assertTrue(all(args[2] >> training.CASE_BITS == seed for _, args in rows))
                stage.pop("correction")

    def test_corrective_loop_survives_resume_and_never_credits_readiness_as_an_exam(self):
        t = self.trainer
        t.begin("speed")
        t.stage = lesson(7, [dict(level=i) for i in range(1, 7)], t.skill.levels)
        tighten(t.stage, t.stage["needed"], t.skill.levels)
        t.report.update(curriculum=t.stage, current=mark(300, t.skill.deadline),
                        blind=dict(total=300, passed=0), developmentGeneration=t.generation)
        trial = dict(error=.5, seconds=1., success=True, efficiency=.8, stability=.9, progress=1.,
                     proposals=1, states=np.ones((2, training.INPUTS)), actions=np.ones((2, 8)))
        seen = []
        def simulate(actor, starts, *, practice=False, diagnose=False):
            rows = list(starts)
            seed = rows[0][1][2] >> training.CASE_BITS
            if practice:
                self.assertEqual(practice.radius, 2)
                return [(trial, trial, trial)]*len(rows)
            if seed == t.seed(1):
                self.assertTrue(diagnose)
                return [trial]*len(rows)
            self.assertFalse(diagnose)
            self.assertNotIn(seed, seen)
            seen.append(seed)
            if seed == t.seed(31, t.generation):
                self.assertTrue(correcting(t.stage)["checking"])
                self.assertEqual(t.report["phase"], "learning")
                self.assertEqual(len(rows), 300)
            if (seed == t.seed(21, t.generation) and len(seen) <= 8) or len(seen) == 9:
                # Three marginal misses in one group. Fails only under
                # the final two-unit and 98% per-group requirements.
                return [dict(trial, error=2.1) if i in (0, 3, 6) else trial for i in range(len(rows))]
            return [trial]*len(rows)
        with patch.object(t, "simulate", side_effect=simulate), patch.object(training, "learn", return_value=16):
            self.assertFalse(t.qualify())
            t.restore(t.path)
            self.assertFalse(correcting(t.stage))
            t.update()
            self.assertFalse(t.qualify())
            self.assertEqual(len(seen), 8)
            trigger = t.generation
            self.assertEqual(correcting(t.stage)["startedGeneration"], trigger)
            for _ in range(7):
                t.update()
                self.assertFalse(t.qualify())
            t.restore(t.path)
            self.assertEqual(correcting(t.stage)["focused"], 84)
            self.assertEqual(len(seen), 8)
            t.update()
            self.assertFalse(t.qualify())
            self.assertFalse(t.qualify())
            self.assertEqual(len(seen), 9)
            t.restore(t.path)
            c = correcting(t.stage)
            self.assertEqual((c["checks"], c["result"]["passed"], c["focused"]), (1, 297, 0))
            self.assertEqual(t.report["lastExam"]["generation"], trigger)
            self.assertFalse(t.report["exams"])
            for _ in range(8):
                t.update()
            self.assertTrue(t.qualify())
            self.assertEqual(seen[9], t.seed(31, t.generation))
            self.assertEqual(len(seen[10:]), 3 + 6 + 3)
            self.assertNotIn("correction", t.stage)
            self.assertEqual(len(t.stage["cleared"]), 7)

    def test_real_training_update_and_interrupted_evaluation_restore(self):
        trainer = self.trainer
        trainer.begin("car_control")
        before = [v.detach().clone() for v in trainer.model.net.parameters()]
        with patch.object(training, "PRACTICE", 6), patch.object(training, "DEVELOPMENT", 6):
            trainer.prepare()
            trainer.update()
        self.assertTrue(any(not torch.equal(b, a) for b, a in zip(before, trainer.model.net.parameters())))
        self.assertEqual(trainer.report["reward"]["comparisons"], 6)
        self.assertEqual(trainer.report["attempts"], 6)
        self.assertEqual(trainer.generation, 99)
        self.assertFalse(trainer.qualify())
        trainer.generation += 1
        trainer.restore(trainer.path)
        self.assertEqual(trainer.generation, 99)
        self.assertEqual(trainer.stage["level"], 1)
        self.assertFalse(trainer.advance())
        (self.folder / "paused").touch()
        with self.assertRaises(training.Paused):
            trainer.check()

    def test_intermediate_retest_failure_triggers_bounded_rehearsal(self):
        trainer = self.trainer
        trainer.begin("speed")
        stage = trainer.stage
        stage.update(lesson(4, standards=trainer.skill.levels))
        tighten(stage, stage["needed"], trainer.skill.levels)
        budget = trainer.skill.deadline
        trainer.report.update(current=mark(300, budget), blind=dict(total=300, passed=0),
                              developmentGeneration=trainer.generation)

        def assess(actor, seed, count, **kwargs):
            return mark(count, budget, missed=40 if kwargs.get("level") == 2 else 0)

        with patch.object(trainer, "evaluate", side_effect=assess):
            self.assertFalse(trainer.qualify())
        self.assertFalse(stage["cleared"])
        self.assertEqual([r["qualified"] for r in stage["retention"]], [True, False])
        last = trainer.generation + training.ASSESSMENT_INTERVAL
        self.assertEqual(stage["rehearse"], dict(level=2, through=last))
        self.assertEqual(trainer._review_level(last), 2)
        self.assertIsNone(trainer._review_level(last+1))

    def test_graduation_is_separate_and_cannot_skip_any_level_or_earlier_retest(self):
        trainer = self.trainer
        trainer.begin(ORDER[1])
        for level in range(1, 8):
            self.assertEqual(trainer.stage["level"], level)
            self.assertFalse(trainer.advance())
            budget = trainer.skill.deadline
            trainer.report.update(current=mark(300, budget), blind=dict(total=300, passed=0),
                                  developmentGeneration=trainer.generation)
            self.assertFalse(trainer.qualify())
            tighten(trainer.stage, trainer.stage["needed"], trainer.skill.levels)
            calls = []
            def check(act, seed, count, **kwargs):
                calls.append(seed)
                return mark(count, budget)
            with patch.object(trainer, "evaluate", side_effect=check):
                self.assertTrue(trainer.qualify())
            self.assertEqual(len(set(calls)), 3 + level-1 + (3 if level == 7 else 0))
            self.assertNotIn(trainer.seed(1), calls)
            self.assertNotIn(trainer.seed(2, trainer.generation), calls)
            if level == 7:
                trainer.stage["graduation"][1]["worst"] = 2.01
                with self.assertRaises(ValueError):
                    trainer.advance()
                trainer.stage["graduation"][1]["worst"] = 2.
            self.assertEqual(trainer.advance(), level == 7)
            self.assertTrue(trainer.path.with_name(f"level-{level}.pt").exists())
        trainer.begin(ORDER[2])
        self.assertEqual(trainer.stage["level"], 1)
        self.assertEqual(trainer.report["suite"]["completed"], list(ORDER[:2]))
        self.assertEqual(list(trainer.model.certificates), [ORDER[1]])
        self.assertIs(academy_recall.select(trainer.model, ORDER[2]), trainer.model)
        before = torch.random.get_rng_state()
        prior = academy_recall.select(trainer.model, ORDER[1])
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertFalse(prior.training)
        self.assertFalse(any(p.requires_grad for p in prior.parameters()))
        self.assertFalse(prior.certificates)
        self.assertEqual(set(prior.state_dict()), set(trainer.model.state_dict()))
        ref = trainer.model.certificates[ORDER[1]]
        wrong = academy_recall.Certificate(ref.path, ref.run+1, ref.generation)
        with patch.dict(trainer.model.certificates, {ORDER[1]: wrong}), self.assertRaises(ValueError):
            academy_recall.select(trainer.model, ORDER[1])
        with patch.object(trainer, "simulate", return_value=[
                dict(success=True, seconds=1., error=.5, progress=1., efficiency=.85, stability=.95)
                for _ in range(9)]) as simulate:
            trainer.recall()
            trainer.recall()
            self.assertEqual(simulate.call_count, 1)
            self.assertIs(simulate.call_args.args[0], prior)
            self.assertEqual({a[2] >> training.CASE_BITS for _, a in simulate.call_args.args[1]},
                             {trainer.seed(6, trainer.generation)})
            self.assertEqual(trainer.report["recall"]["passed"], 9)
            self.assertEqual(trainer.stage["successes"], 0)
        previous = trainer.report["lastExam"]
        self.assertEqual((previous["skill"], previous["level"]), (ORDER[1], 7))
        self.assertEqual((len(previous["exams"]), len(previous["retention"]), len(previous["graduation"])), (3, 6, 3))
        self.assertTrue(all("seed" not in score for score in previous["graduation"]))
        self.assertFalse(trainer.report["exams"])
        self.assertFalse(trainer.stage["graduation"])

    def test_one_failed_exam_ends_a_frozen_attempt(self):
        trainer = self.trainer
        trainer.begin("speed")
        budget = trainer.skill.deadline
        trainer.report.update(current=mark(300, budget), blind=dict(total=300, passed=0),
                              developmentGeneration=trainer.generation)
        tighten(trainer.stage, trainer.stage["needed"], trainer.skill.levels)
        with patch.object(trainer, "evaluate", return_value=mark(600, budget, 80)) as evaluate:
            self.assertFalse(trainer.qualify())
            self.assertFalse(trainer.qualify())
            evaluate.assert_called_once()
        self.assertFalse(trainer.advance())

    def test_last_exam_survives_practice_and_restart_until_the_next_frozen_exam(self):
        trainer = self.trainer
        trainer.begin("car_control")
        start = trainer.generation
        budget = trainer.skill.deadline
        full = mark(300, budget)
        trainer.report.update(current=full, blind=dict(total=300, passed=0), developmentGeneration=start)
        tighten(trainer.stage, trainer.stage["needed"], trainer.skill.levels)
        failure = mark(600, budget, 75)
        with patch.object(trainer, "evaluate", return_value=failure):
            self.assertFalse(trainer.qualify())
        demo = dict(error=.3, seconds=1., success=True, efficiency=.8, stability=.9, progress=1.,
                    proposals=1, states=np.zeros((2, training.INPUTS)), actions=np.ones((2, 8)))
        with patch.object(trainer, "simulate", return_value=[(demo, demo, demo)]*24), \
                patch.object(trainer, "evaluate", return_value=full), patch.object(training, "learn", return_value=16):
            trainer.update()
        trainer.restore(trainer.path)
        self.assertEqual(trainer.report["lastExam"]["generation"], start)
        self.assertEqual(trainer.report["lastExam"]["exams"], [failure])
        self.assertEqual(trainer.report["exams"], [])
        self.assertFalse(trainer.advance())
        def new_exam(*args, **kwargs):
            self.assertNotIn("lastExam", trainer.report)
            self.assertEqual(trainer.report["phase"], "exam")
            return mark(600, budget, 24)
        with patch.object(trainer, "evaluate", side_effect=new_exam):
            self.assertFalse(trainer.qualify())
        self.assertEqual(trainer.report["lastExam"]["generation"], start+1)
        self.assertEqual(trainer.report["lastExam"]["exams"][0]["passed"], 576)

    def test_eight_sequential_updates_checkpoint_every_start_and_test_once(self):
        trainer = self.trainer
        trainer.begin("car_control")
        start = trainer.generation
        mark0 = mark(300, trainer.skill.deadline, 100)
        trainer.report.update(current=mark0, blind=dict(total=300, passed=0),
                              developmentGeneration=start, bestGeneration=start, best=mark0)
        miss = dict(error=12., seconds=3., success=False, efficiency=.4, stability=.5,
                    progress=.1, proposals=1, states=np.zeros((2, training.INPUTS), np.float32),
                    actions=np.ones((2, 8), np.float32))
        with patch.object(trainer, "simulate", return_value=[(miss, miss, miss)]*24), \
                patch.object(trainer, "evaluate", return_value=mark0) as evaluate, \
                patch.object(training, "learn", return_value=16) as learn:
            for update in range(1, 9):
                trainer.update()
                self.assertEqual(trainer.report["attempts"], 24 * update)
                self.assertEqual(trainer.report["steps"], 16 * update)
                self.assertEqual(trainer.report["developmentGeneration"], start + 8*(update//8))
                self.assertEqual(evaluate.call_count, update // 8)
                if update == 3:
                    trainer.restore(trainer.path)
                    self.assertEqual((trainer.generation, trainer.report["developmentGeneration"]), (start+3, start))
            self.assertEqual(len({call.args[3] for call in learn.call_args_list}), 8)
            self.assertEqual([row["generation"] for row in trainer.report["history"]], [start+8])
            self.assertAlmostEqual(trainer.report["throughput"]["practicePerMinute"],
                                   trainer.report["throughput"]["generationsPerMinute"] * 24)

    def test_stale_perfect_marks_cannot_unlock_exams_or_a_certificate(self):
        trainer = self.trainer
        trainer.begin("car_control")
        full = mark(300, trainer.skill.deadline)
        trainer.report.update(current=full, blind=dict(total=300, passed=0),
                              developmentGeneration=trainer.generation-1)
        tighten(trainer.stage, trainer.stage["needed"], trainer.skill.levels)
        trainer.checkpoint()
        trainer.restore(trainer.path)
        with patch.object(trainer, "evaluate", side_effect=AssertionError("stale exam")):
            self.assertFalse(trainer.qualify())
        trainer.stage["cleared"].append({"level": 1})
        with self.assertRaises(ValueError):
            trainer.advance()
        self.assertFalse(trainer.path.with_name("level-1.pt").exists())

    def test_recheck_first_refit_then_resume_full_practice_cycles_after_repeated_failures(self):
        trainer = self.trainer
        trainer.begin("car_control")
        full = mark(300, trainer.skill.deadline)
        trainer.report.update(current=full, blind=dict(total=300, passed=0),
                              developmentGeneration=trainer.generation)
        tighten(trainer.stage, trainer.stage["needed"]-1, trainer.skill.levels)
        valid = dict(error=.5, seconds=1., success=True, efficiency=.8, stability=.9,
                     progress=1., proposals=1, states=np.ones((2, training.INPUTS)), actions=np.ones((2, 8)))
        with patch.object(trainer, "simulate", return_value=[(valid, valid, valid)]*24), \
                patch.object(trainer, "evaluate", return_value=full) as evaluate, \
                patch.object(training, "learn", return_value=16):
            trainer.update()
            self.assertEqual(evaluate.call_count, 1)
            trainer.report["exams"] = [mark(600, trainer.skill.deadline, 100)]
            trainer.update()
            self.assertEqual(evaluate.call_count, 2)
            self.assertFalse(trainer.report["exams"])
            self.assertEqual(trainer.report["developmentGeneration"], trainer.generation)
            checked = trainer.generation
            trainer.report["exams"] = [mark(600, trainer.skill.deadline, 100)]
            for i in range(1, 8):
                trainer.update()
                self.assertEqual(trainer.report["developmentGeneration"], checked)
                self.assertFalse(trainer.qualify())
                self.assertEqual(evaluate.call_count, 2)
                if i == 3:
                    trainer.restore(trainer.path)
                    self.assertEqual(trainer.report["examSetbacks"], 2)
            trainer.update()
            self.assertEqual(evaluate.call_count, 3)
            self.assertEqual(trainer.report["developmentGeneration"], checked + 8)
