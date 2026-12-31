import contextlib
from copy import deepcopy
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import academy_train as academy
from academy_curriculum import COMPONENTS, DRIVING, GROUND, lesson, tighten
from academy_drive import grade_drives
from academy_model import Driver, controller, instructor, learn
from academy_rewards import driving_rewards, preferred_actions


def mark(a=100, b=100, c=100, *, seconds=4., miss=80.):
    return dict(passed=a + b + c, total=300, seconds=seconds, miss=miss, p95=miss+1,
                proficiency=dict.fromkeys(COMPONENTS, a + b + c),
                groups=dict(straight=[a, 100], turn=[b, 100], reverse=[c, 100]))


class DrivingTests(unittest.TestCase):
    def test_parallel_drives_preserve_order_and_retry_scales(self):
        fields = academy.DrivingFields(3)
        self.addCleanup(fields.close)
        teacher = controller(partial(instructor, aim=.12, precision=True))
        for count, policy in ((48, academy.blind_driver()), (49, teacher), (106, controller(Driver(precision=True).eval())),
                              (192, academy.explore(
                controller(Driver(precision=True).eval()), 192, 445))):
            options = dict(level=7, redirects=2, fast=True, radius=2, max_speed=2,
                           collect=True, deadlines=np.linspace(.15, 6., count))
            serial = academy.run_batch(32462, count, policy, **options)
            parallel = academy.run_batch(32462, count, policy, fields=fields, **options)
            for key, expected in serial.items():
                with self.subTest(key=key, count=count):
                    if isinstance(expected, np.ndarray):
                        np.testing.assert_array_equal(expected, parallel[key])
                    else:
                        self.assertEqual(expected, parallel[key])

    def test_interrupted_batch_is_retried_only_once(self):
        fields = academy.DrivingFields(2)
        self.addCleanup(fields.close)
        with patch("academy_workers.ProcessPoolExecutor") as create:
            lanes = [Mock() for _ in range(4)]
            create.side_effect = lanes
            lanes[1].submit.return_value.result.side_effect = BrokenProcessPool()
            lanes[3].submit.return_value.result.side_effect = IndexError()
            with self.assertRaises(IndexError), contextlib.redirect_stdout(io.StringIO()):
                academy.run_batch(9871, 6, controller(instructor), fields=fields)
            self.assertEqual(create.call_count, 4)
            for lane in lanes:
                lane.submit.assert_called_once()
                lane.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
            for before, after in zip(lanes[:2], lanes[2:]):
                self.assertEqual(before.submit.call_args.args, after.submit.call_args.args)

    def test_exponential_rewards_are_shared_and_tighten_at_every_level(self):
        for skill in (GROUND, replace(GROUND, name="Placement", units="distance to aim point",
                                      levels=(DRIVING[0], DRIVING[4], DRIVING[-1]))):
            last_slope = 0
            for level in range(1, len(skill.levels)+1):
                state = lesson(level, standards=skill.levels)
                errors = np.linspace(0, state["practiceRadius"], 5)
                measured = dict(completed=[True] * 5, error=errors,
                                speed=[1.] * 5, efficiency=[1.] * 5, stability=[1.] * 5)
                result = skill.rewards(state, **measured)
                self.assertGreater(result.slope, last_slope)
                last_slope = result.slope
                self.assertAlmostEqual(result.total[0], 1.)
                self.assertTrue((np.diff(result.total) < 0).all())
                self.assertTrue((np.diff(result.total, n=2) > 0).all())
                tighten(state, state["needed"], skill.levels)
                measured.update(error=errors[:2], completed=[True]*2,
                                speed=[1.]*2, efficiency=[1.]*2, stability=[1.]*2)
                if errors[1] <= state["practiceRadius"]:
                    self.assertLess(skill.rewards(state, **measured).total[1], result.total[1])
                else:
                    with self.assertRaises(ValueError):
                        skill.rewards(state, **measured)
            self.assertEqual(last_slope, 2.)
            np.testing.assert_allclose(result.components["precision"], .3 * np.exp(-np.arange(5) / 2))

    def test_no_failed_stop_can_beat_a_valid_stop_or_collect_speed_or_hold_points(self):
        state = lesson(7)
        tighten(state, state["needed"])
        metrics = dict(completed=[False, True], error=[0., 2.], speed=[1., 0.],
                       efficiency=[1., 0.], stability=[1., 0.])
        result = GROUND.rewards(state, **metrics)
        self.assertAlmostEqual(result.total[0], .1)
        self.assertGreaterEqual(result.total[1], .4)
        for component in ("completion", "speed", "stability"):
            self.assertEqual(result.components[component][0], 0.)
        self.assertAlmostEqual(result.summary()["mean"], result.total.mean())
        for invalid in (dict(completed=[1, 0]), dict(error=[1., -1]), dict(speed=[np.nan, 1.]),
                        dict(stability=[1.]), dict(efficiency=[.2, 1.1])):
            with self.assertRaises(ValueError):
                GROUND.rewards(state, **{**metrics, **invalid})
        with self.assertRaises(ValueError):
            driving_rewards(GROUND, state, dict(radius=3))

    def test_matched_practice_credits_the_actual_winning_inputs_once_per_attempt(self):
        run = dict(total=4, states=np.zeros((6, 5)), owners=np.array([0, 1, 2, 3, 0, 0]),
                   proficient=np.array([True, True, True, False]),
                   durations=np.array([1., 2., 2., np.inf]), actions=np.ones((6, 2)),
                   holding=np.array([False]*5 + [True]), deadlines=np.full(4, 2.))
        alternative = dict(run, actions=-run["actions"])
        advantage = np.array([-.4, .2, 0., .01])
        winners = preferred_actions(run, alternative, advantage)
        # First attempt won in two active steps. The second won in one.
        # Ties, failed pairs and padding the hold with more steps have no vote.
        np.testing.assert_array_equal(winners[:, 5:7], [[1, 1], [1, 1], [-1, -1]])
        np.testing.assert_allclose(winners[:, 7], [.15, .15, .15])
        self.assertIsNone(preferred_actions(run, run, np.zeros(4)))
        for change in (dict(states=run["states"]+1), dict(deadlines=run["deadlines"]+.1)):
            with self.assertRaises(ValueError):
                preferred_actions(run, dict(alternative, **change), advantage)

    def test_reward_advantage_changes_learned_controls_with_identical_teacher(self):
        original = Driver()
        for parameter in original.parameters():
            torch.nn.init.zeros_(parameter)
        states = np.zeros((8, 5), dtype=np.float32)
        def update(weight):
            driver = deepcopy(original)
            examples = np.column_stack((states, np.ones((8, 2)), np.full(8, weight)))
            optimizer = torch.optim.SGD(driver.parameters(), lr=.1)
            torch.manual_seed(10)
            learn(driver, optimizer, states, steps=1, batch_size=128, preferred=examples)
            return driver(torch.zeros(1, 5)).detach().numpy()
        base, slight, strong = (update(w) for w in (0., .1, .6))
        self.assertTrue((base < slight).all())
        self.assertTrue((slight < strong).all())

    def test_every_skill_needs_independent_cases_and_shrinking_tolerances(self):
        with self.assertRaises(ValueError):
            replace(GROUND, exams=("easy",) * 3)
        with self.assertRaises(ValueError):
            replace(GROUND, levels=DRIVING + (DRIVING[-1],))
        with self.assertRaises(ValueError):
            replace(GROUND, levels=DRIVING[:3])
        spec = DRIVING[-2]
        good = mark(95, 99, 100, miss=5)
        self.assertTrue(GROUND.passes(good, 300, spec, 4))
        for change in (dict(p95=8.01), dict(p95=None), dict(miss=5.01), dict(seconds=4.01)):
            self.assertFalse(GROUND.passes({**good, **change}, 300, spec, 4))
        self.assertFalse(GROUND.passes(mark(94, 100, 100, miss=4), 300, spec, 4))

    def test_final_level_needs_98_percent_jointly_in_every_group_and_every_exam(self):
        level = len(DRIVING)
        state = lesson(level, [dict(level=i) for i in range(1, level)])
        tighten(state, state["needed"])
        self.assertEqual((state["overall"], state["direction"]), (.98, .98))
        reference = mark()
        dev = dict(mark(98, 98, 98, miss=0.9), worst=2.)
        state["retention"] = [dict(dev, level=i, qualified=True, timeBudget=4.)
                              for i in range(1, level)]
        blind = mark(0, 0, 0)
        exam = dict(dev, passed=588, total=600, timeBudget=4.,
                    proficiency=dict.fromkeys(COMPONENTS, 588),
                    groups={g: [196, 200] for g in GROUND.groups})
        exams = [deepcopy(exam) for _ in range(3)]
        def passes():
            return GROUND.can_advance(state, dev, reference, blind, exams, 300, 600)
        self.assertFalse(passes())
        for index in range(3):
            state["graduation"].append(dict(deepcopy(exam), seed=str(2**128+index)))
        self.assertTrue(passes())
        state["graduation"][1]["groups"]["straight"][0] -= 1
        state["graduation"][1]["groups"]["turn"][0] += 1
        self.assertFalse(passes(), "An aggregate 98% cannot hide an individual weak group")
        state["graduation"][1] = deepcopy(state["graduation"][0])
        self.assertFalse(passes(), "Graduation must use three distinct seeds")
        state["graduation"][1]["seed"] = str(2**128+1)
        exams[1]["worst"] = 2.00001
        self.assertFalse(passes())
        exams[1]["worst"] = 2.
        self.assertTrue(passes())
        state["retention"][0].update(mark(100, 96, 99, miss=.9))
        self.assertFalse(passes())
        state["retention"][0].update(mark(100, 98, 99, miss=.9), worst=2.01)
        self.assertFalse(passes(), "Retests cannot use the easier first-level radius")
        state["retention"][0]["worst"] = 2.
        self.assertTrue(passes())
        for stage in (dev, exams[1], state["retention"][0], state["graduation"][2]):
            for key in COMPONENTS:
                with self.subTest(component=key), patch.dict(stage["proficiency"], {key: stage["passed"]-1}):
                    self.assertFalse(passes())
        del dev["proficiency"]
        self.assertFalse(passes())

    def test_driving_credits_pace_against_each_start_and_requires_joint_proficiency(self):
        stage = lesson(7)
        tighten(stage, stage["needed"])
        n = 9
        # The one-second hold is mandatory. Two seconds of travel gives
        # one frame of leeway at 3%, despite a longer physical timeout.
        teacher = dict(durations=np.full(n, 3.), arrival=np.full(n, 3.), efficiency=np.full(n, .8))
        teacher["durations"][-1] = np.inf
        elapsed = 3 + np.array([-1, 0, 1, 2, 0, 0, 0, 0, 2])/15
        run = dict(elapsed=elapsed, durations=elapsed.copy(), deadlines=np.full(n, 3.2),
                   radius=2., errors=np.ones(n), stability=np.ones(n), efficiency=np.full(n, .8),
                   holdBreaks=np.zeros(n, dtype=int),
                   groups={name: [3, 3] for name in GROUND.groups}, trace={})
        run["efficiency"][4] = .7
        run["stability"][5] = .9
        run["errors"][6] = 2.01
        run["durations"][7] = np.inf
        grade_drives(run, (teacher, 1.03), np.repeat(GROUND.groups, 3), 3)
        self.assertFalse(run["trace"]["passed"])
        self.assertEqual(run["groups"], dict(straight=[3, 3], turn=[0, 3], reverse=[0, 3]))
        self.assertEqual(run["proficiency"], dict(completion=8, precision=7, speed=6,
                                                  efficiency=7, stability=7))
        self.assertEqual(run["passed"], 3)
        reward = driving_rewards(GROUND, stage, run)
        np.testing.assert_allclose(reward.components["speed"], [.15, .12, .09] + [0.] * 6)
        self.assertTrue((reward.total[3:] <= .1).all())

    def test_practice_and_exams_use_identical_standards_on_parallel_fields(self):
        fields = academy.DrivingFields(2)
        self.addCleanup(fields.close)
        drive = controller(partial(instructor, aim=.12, precision=True))
        options = academy.course(8052, 36, 7, variant=2, fields=fields)
        parallel = academy.run_batch(8052, 36, drive, **options)
        single = academy.examine_course(8052, 36, 7, 2, drive)
        self.assertEqual(parallel["groups"], single["groups"])
        self.assertEqual(parallel["proficiency"], single["proficiency"])
        self.assertGreater(parallel["passed"], 32)

    def test_wide_error_tail_earns_no_practice_credit(self):
        stage = lesson(len(DRIVING))
        tighten(stage, stage["needed"])
        self.assertEqual(GROUND.practice_credit(stage, mark(miss=.5)), 300)
        self.assertEqual(GROUND.practice_credit(stage, dict(mark(miss=.5), p95=1.96)), 0)

    def test_late_stop_training_requires_a_matched_reference_success(self):
        batch = dict(radius=2, durations=np.array([np.inf, 2, np.inf, np.inf]),
                     proficient=np.array([False, True, False, False]),
                     holdBreaks=np.array([1, 0, 0, 0]), holding=np.array([False, True, False, False, False]),
                     errors=np.array([1, 1, 22, 1]), owners=np.array([0, 0, 1, 2, 3]),
                     states=np.array([[8, 0, 100, 0, 0], [1, 0, 0, 0, 0], [40, 0, 10, 0, 0],
                                      [20, 0, 50, 0, 0], [40, 0, 50, 0, 0]]))
        example = dict(batch, durations=np.array([2, 2, 2, np.inf]), states=batch["states"].copy())
        example["states"][0, 2] = 60
        fixes = academy.braking_states(batch, example)
        np.testing.assert_array_equal(fixes[:, 2], [100, 0, 50, 60, 0, 50])

    def test_first_hold_and_early_finish_beat_a_last_correction_to_dead_center(self):
        stage = lesson(7)
        tighten(stage, stage["needed"])
        sample = dict(radius=2., proficient=np.array([True, True, False]), errors=np.array([1.8, 0., 0.]),
                      pace=np.array([1., .8, 1.]), efficiency=np.ones(3), stability=np.ones(3),
                      holdBreaks=np.array([0, 1, 0]))
        reward = driving_rewards(GROUND, stage, sample)
        self.assertGreater(reward.total[0], reward.total[1])
        self.assertGreater(reward.components["precision"][1], reward.components["precision"][0])
        np.testing.assert_allclose(reward.components["completion"], [.6, .6, 0])
        np.testing.assert_allclose(reward.components["stability"], [.1, .05, 0])
        self.assertLessEqual(reward.total[2], .03751)

    def test_reference_escapes_a_tight_turn_before_the_precision_lesson(self):
        # The fourth car used to orbit more than 300 units from the mark
        # for the entire 12-second timeout. A valid hold must finish the run.
        options = academy.course(2612265224, 9, 6, variant=0, native_brake=True)
        reference = options["benchmark"][0]
        self.assertEqual(reference["passed"], 9)
        self.assertLess(reference["durations"][3], 12.)
        self.assertLessEqual(reference["errors"][3], DRIVING[5].radius)

    def test_turn_escape_and_pedal_calibration_are_learned_and_saved(self):
        states = torch.tensor([[25., 300., 610., 0., 2.2], [25., -300., 610., 0., -2.2],
                               [1.65, 0., 0., 0., 0.], [1.65, 0., 32., 0., 0.],
                               [300., 10., 610., 0., 2.2]])
        labels = instructor(states, aim=.12, precision=True)
        torch.testing.assert_close(labels[:2], torch.tensor([[1., 0.], [1., 0.]]))
        model = Driver(precision=True).eval()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
            model.net[-1].bias.copy_(torch.tensor([.25, .5]))
        before = model(states)
        self.assertEqual(before[2, 0], .25)
        academy.tune_stop(model, 1)
        self.assertEqual(model(states)[2, 0], 0)
        torch.testing.assert_close(model(states)[:2], before[:2])
        academy.tune_stop(model, 2)
        fresh = Driver(precision=True).eval()
        fresh.load_state_dict(model.state_dict())
        torch.testing.assert_close(fresh(states)[:2], labels[:2])
        torch.testing.assert_close(fresh(states)[3:], before[3:])
        self.assertEqual(fresh(states)[2, 0], 0)

    def test_practice_update_cannot_trade_away_passes_or_accuracy(self):
        stage = lesson(7)
        tighten(stage, stage["needed"])
        def batch(count, broken=0, error=.6):
            ok = np.arange(6) < count
            return dict(total=6, passed=count, proficient=ok, holdBreaks=(np.arange(6)<broken).astype(int),
                        holdTicks=120*ok, radius=2., errors=np.full(6,error), pace=np.full(6,.8),
                        durations=np.where(ok,4.,np.inf), efficiency=np.ones(6), stability=np.ones(6),
                        groups={key:[int(ok[i::3].sum()),2] for i,key in enumerate(GROUND.groups)},
                        proficiency=dict.fromkeys(COMPONENTS,count))
        incumbent = batch(5, 2)
        self.assertTrue(academy.prefer_update(stage,batch(6,2,1.5),incumbent))
        self.assertTrue(academy.prefer_update(stage,batch(5,1,1.5),incumbent))
        self.assertFalse(academy.prefer_update(stage,batch(4,0,0.),incumbent))
        self.assertFalse(academy.prefer_update(stage,batch(6,0,1.7),incumbent))
        self.assertFalse(academy.prefer_update(stage,batch(5,3,0.),incumbent))

    def test_driving_learns_from_one_frozen_focus_and_reports_unweighted_points(self):
        trainer = academy.Academy(Path("."))
        trainer.run_id = 75
        trainer.model = Driver()
        stage = trainer.report["curriculum"]
        n = 6
        batch = dict(radius=stage["practiceRadius"], total=n, passed=n, proficient=np.ones(n, bool),
                     errors=np.full(n, 10.), pace=np.full(n, .8), efficiency=np.ones(n),
                     stability=np.ones(n), states=np.zeros((n, 5)), actions=np.ones((n, 2)),
                     deadlines=np.full(n, 12.), owners=np.arange(n), holding=np.zeros(n, bool))
        trial = dict(batch, errors=np.zeros(n), pace=np.full(n, .75), actions=-batch["actions"])
        normal = driving_rewards(GROUND, stage, batch)
        self.assertTrue(np.all(driving_rewards(GROUND, stage, trial).total > normal.total))
        prior = dict.fromkeys(COMPONENTS, .2)
        # The slower alternative wins on raw points but loses when the
        # original's weaker speed is taken into account.
        for level in (1, 2):
            trainer.report["reward"] = dict(level=level, focus=prior)
            with patch.object(academy, "run_batch", return_value=trial), \
                    patch.object(academy, "training_focus", wraps=academy.training_focus) as choose, \
                    patch.object(academy, "learning_values", wraps=academy.learning_values) as values:
                samples, incumbent = trainer.compare(11, 7, {}, batch)
                focus = trainer.report["reward"]["focus"]
                self.assertGreater(focus["speed"], focus["precision"])
                self.assertFalse(academy.prefer_update(stage, trial, batch, focus))
            choose.assert_called_once()
            self.assertEqual(choose.call_args.args[0].summary(), normal.summary())
            self.assertIs(choose.call_args.args[1], prior if level == 1 else None)
            self.assertEqual(choose.call_args.kwargs, dict(controlled=False))
            self.assertEqual(values.call_count, 4)
            for call in values.call_args_list:
                self.assertIs(call.args[1], focus)
                self.assertEqual(call.kwargs, dict(controlled=False))
            self.assertIs(incumbent, batch)
            np.testing.assert_array_equal(samples[:, 5:7], batch["actions"])
            reward = trainer.report["reward"]
            self.assertEqual(reward["improved"], n)
            self.assertEqual(reward["mean"], normal.summary()["mean"])

    def test_final_calibration_cannot_trade_passes_or_clean_holds_for_higher_value(self):
        trainer = academy.Academy(Path("."))
        trainer.model = Driver(precision=True)
        trainer.model.neutral.fill_(.08)  # legacy calibration
        stage = trainer.report["curriculum"] = lesson(len(DRIVING))
        tighten(stage, stage["needed"])
        n = 12
        batch = dict(radius=2., total=n, passed=n, proficient=np.ones(n, bool),
                     holdBreaks=np.zeros(n, int), holdTicks=np.full(n, 120), durations=np.full(n, 3.),
                     errors=np.ones(n), pace=np.full(n, .8), efficiency=np.ones(n), stability=np.ones(n),
                     groups={key: [4, 4] for key in GROUND.groups}, proficiency=dict.fromkeys(COMPONENTS, n))
        focus = dict.fromkeys(COMPONENTS, .2)
        for loses_pass in (True, False):
            trial = deepcopy(batch)
            trial["pace"].fill(1.)
            if loses_pass:
                trial["passed"] -= 1
                trial["proficient"][0] = False
                trial["groups"]["straight"][0] -= 1
                trial["proficiency"]["efficiency"] -= 1
                trial["efficiency"][0] = .1
            else:
                trial["holdBreaks"][0] = 1
            with patch.object(academy, "run_batch", return_value=trial), \
                    patch.object(academy, "training_focus", return_value=focus) as choose, \
                    patch.object(academy, "learning_values",
                                 side_effect=lambda r, f, **kwargs: r.components["speed"]) as values, \
                    patch.object(academy, "preferred_actions") as actions:
                _, incumbent = trainer.compare(11, 4, {}, batch)
            self.assertGreater(actions.call_args.args[2].mean(), .01)
            self.assertIs(incumbent, batch)
            self.assertGreater(trainer.model.neutral.item(), 0)
            self.assertEqual(choose.call_args.kwargs, dict(controlled=True))
            self.assertTrue(all(call.kwargs["controlled"] for call in values.call_args_list))
            self.assertEqual(trainer.report["reward"]["profile"], academy.STOP_PROFILE)

    def test_only_retired_random_cases_can_feed_the_next_update(self):
        data = []
        fixed = academy.examine_course(4401, 60, 1, 0, academy.blind_driver())
        self.assertEqual(data, [])
        scored = academy.examine_course(4401, 60, 1, 0, academy.blind_driver(), retired=data)
        self.assertEqual(fixed, scored)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0].shape[1], 5)
        self.assertTrue(torch.isfinite(data[0]).all())

    def test_each_pass_tightens_the_next_batch_and_failure_never_relaxes_it(self):
        for level in range(1, len(DRIVING) + 1):
            stage = lesson(level)
            before = stage.copy()
            tighten(stage, 1)
            self.assertLess(stage["practiceRadius"], before["practiceRadius"])
            if before["practiceAllowance"] is not None:
                self.assertLess(stage["practiceAllowance"], before["practiceAllowance"])
            once = stage.copy()
            tighten(stage, 0)
            self.assertEqual(stage, once)
            tighten(stage, stage["needed"])
            self.assertEqual(stage["practiceRadius"], stage["radius"])
            self.assertEqual(stage["practiceAllowance"], stage["allowance"])

    def test_neutral_pedal_calibration_is_reproduced_on_reload(self):
        policy = Driver()
        policy.neutral.fill_(.09)  # legacy calibration
        with torch.no_grad():
            policy.net[-1].weight.zero_()
            policy.net[-1].bias.copy_(torch.tensor([.04, .45]))
        saved = Driver().eval()
        saved.load_state_dict(policy.state_dict())
        states = torch.ones(1, 5)
        self.assertTrue(torch.allclose(policy(states), torch.tensor([[.04, .45]])))
        self.assertTrue(torch.allclose(saved(states), torch.tensor([[0., .45]])))

    def test_new_drivers_keep_small_forward_and_reverse_inputs(self):
        for precision in (True, False):
            policy = Driver(precision=precision).eval()
            with torch.no_grad():
                policy.net[-1].weight.zero_()
                for pedal in (-.025, .025):
                    policy.net[-1].bias.copy_(torch.tensor([pedal, -.025]))
                    torch.testing.assert_close(policy(torch.ones(1, 5)), torch.tensor([[pedal, -.025]]))

    def test_entry_requires_accuracy_speed_and_every_heading(self):
        self.assertTrue(academy.ready(mark(90, 95, 100, seconds=4.4, miss=100), mark()))
        self.assertFalse(academy.ready(mark(89), mark()))
        self.assertFalse(academy.ready(mark(94, 95, 95), mark()))
        self.assertFalse(academy.ready(mark(miss=101), mark()))
        self.assertFalse(academy.ready(mark(seconds=4.41), mark()))
        self.assertFalse(academy.qualifies(mark(), academy.EXAM))

    def test_policy_is_mirrored_and_separate_from_demonstrator(self):
        batch = np.array([[101, 380, 70, -51, .8], [101, -380, 70, 51, -.8]], np.float32)
        with patch("academy_model.instructor", side_effect=AssertionError("override")):
            first, second = controller(Driver())(batch)
        np.testing.assert_allclose(first, second * [1, -1], atol=1e-6)
        self.assertTrue(np.all(np.abs(first) <= 1))
        self.assertEqual(controller(instructor)(np.array([[60, 1, 0, 0, 0]], np.float32))[0, 0], 0)

    def test_lesson_update_requires_real_visits(self):
        driver = Driver()
        optimizer = torch.optim.AdamW(driver.parameters())
        with self.assertRaises(ValueError):
            learn(driver, optimizer, [], steps=1, batch_size=128)

    def test_a_different_saved_skill_cannot_inherit_the_current_exams(self):
        driver = Driver()
        report = dict(generation=3, exams=[mark()] * 3)
        bundle = dict(**report, run=4, model=driver.state_dict())
        academy.verify_skill(bundle, 4, report, driver)
        with self.assertRaises(RuntimeError):
            academy.verify_skill(bundle, 5, report, driver)
        with self.assertRaises(RuntimeError):
            academy.verify_skill(bundle, 4, report, Driver())

    def test_exam_seeds_are_isolated_and_one_failure_ends_candidate(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "enabled").touch()
            trainer = academy.Academy(root)
            trainer.run_id = 29
            trainer.model = Driver()
            trainer.optimizer = torch.optim.AdamW(trainer.model.parameters())
            trainer.report.update(generation=5, current=mark(), teacher=mark())
            stage = trainer.report["curriculum"]
            tighten(stage, stage["needed"])
            trainer.checkpoint()
            seen = []
            def attempt(seed, count, policy, **opts):
                if "deadlines" in opts:
                    return dict(durations=np.full(600, 4.), **exam(200))
                seen.append((seed, opts))
                self.assertFalse(opts.get("collect", False))
                self.assertEqual(count, 600)
                self.assertNotIn(seed, [trainer.seed(1), trainer.seed(2, 5)])
                # The saved model controls every exam, even if a different
                # live model is available.
                self.assertEqual(policy(np.ones((3, 5), np.float32)).shape, (3, 2))
                return None

            def exam(n):
                return dict(passed=400+n, total=600, seconds=4, miss=50, p95=80,
                            proficiency=dict.fromkeys(COMPONENTS, 400+n),
                            groups=dict(straight=[200, 200], turn=[200, 200], reverse=[n, 200]))
            with patch.object(academy, "score", side_effect=[exam(200), exam(179)]), \
                    patch.object(academy, "run_batch", side_effect=attempt), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(trainer.examine())
                self.assertFalse(trainer.examine())
            self.assertEqual(len(seen), 2)
            self.assertNotEqual(seen[0][0], seen[1][0])
            self.assertTrue(seen[1][1]["fast"])
            self.assertFalse((root / "ground.pt").exists())
            result = academy.load(trainer.path)["report"]["lastExam"]
            self.assertEqual((result["skill"], result["level"], result["generation"]), ("driving", 1, 5))
            self.assertEqual([r["passed"] for r in result["exams"]], [600, 579])

    def test_driving_correction_alternates_courses_and_rechecks_only_changed_candidates(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            root = Path(name)
            (root / "enabled").touch()
            trainer = academy.Academy(root)
            trainer.run_id = 91
            trainer.model = Driver(precision=True)
            trainer.optimizer = torch.optim.AdamW(trainer.model.parameters())
            cleared = [dict(level=i) for i in range(1, 7)]
            stage = lesson(7, cleared)
            tighten(stage, stage["needed"])
            ready = dict(mark(miss=.6), worst=1.8, timeBudget=4., qualified=True)
            miss = dict(mark(97, 100, 100, miss=.6), worst=1.8, timeBudget=4., qualified=False)
            trainer.report.update(curriculum=stage, current=ready, teacher=ready, reward={"focus": None})
            n = academy.ROLLOUT
            batch = dict(total=n, passed=n, proficient=np.ones(n, bool), holdBreaks=np.zeros(n, int),
                         holdTicks=np.full(n, 120), durations=np.full(n, 4.), radius=2., errors=np.ones(n),
                         states=np.zeros((n, 5)), owners=np.arange(n), holding=np.zeros(n, bool),
                         groups={key: [n//3, n//3] for key in GROUND.groups}, proficiency=dict.fromkeys(COMPONENTS, n))

            def update(model, *args, **kwargs):
                model.release_distance.add_(.01)
                return .01

            with patch.object(academy, "run_batch", return_value=batch), \
                    patch.object(academy, "learn", side_effect=update), \
                    patch.object(academy, "prefer_update", side_effect=[True, False, False, False, True, True]), \
                    patch.object(trainer, "compare", return_value=(None, batch)) as compare, \
                    patch.object(trainer, "record"), patch.object(trainer, "develop"), \
                    patch.object(academy, "examine_course", side_effect=[miss, miss, miss, ready,
                                                                        {"qualified": False}]) as exams:
                # Miss the same formal retest on two successive candidates.
                trainer.next_course = trainer.plan(12, stage)
                trainer.prefetch = True
                for generation in (10, 11):
                    trainer.report.update(generation=generation, exams=[{"qualified": True}] * 3)
                    stage["retention"] = [dict(ready, level=i) for i in (1, 2)]
                    trainer.checkpoint()
                    self.assertFalse(trainer.examine())
                self.assertEqual(stage["correction"]["target"], n)
                for i, checks in enumerate((2, 3, 3, 3, 3, 5)):
                    trainer.generation()
                    options = compare.call_args.args[2]
                    self.assertEqual(options["level"], 3 if i % 2 == 0 else 7)
                    self.assertEqual((options["radius"], options["max_speed"]), (2., 2.))
                    if not i % 2:
                        self.assertEqual((options["redirects"], options["fast"]), (2, False))
                    self.assertFalse(trainer.examine())
                    self.assertEqual(exams.call_count, checks)
                    if i == 1:
                        saved = academy.load(trainer.path)["report"]["curriculum"]["correction"]
                        self.assertEqual((saved["checks"], saved["practice"], saved["result"]["passed"]), (1, 0, 297))
                # The rejected pair earned no new draw. The successful 300-start
                # check opened a fresh 600-start exam without crediting a retest.
                for call, generation in zip(exams.call_args_list[2:4], (13, 17)):
                    self.assertEqual(call.args[:4], (trainer.seed(13, generation), 300, 3, 2))
                    self.assertIs(call.args[5], DRIVING[-1])
                self.assertEqual(exams.call_args.args[:4], (trainer.seed(4, 17), 600, 7, 0))
                self.assertNotIn("correction", stage)
                self.assertEqual((stage["retention"], stage["cleared"]), ([], cleared))
                self.assertFalse(trainer.certificate().exists())

    @unittest.skipUnless(torch.cuda.is_available(), "requires the neural CUDA environment")
    def test_existing_final_level_is_regraded_without_changing_weights_or_cleared_levels(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            trainer = academy.Academy(folder)
            trainer.run_id = 54
            trainer.model = Driver(precision=True)
            trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=.0008, fused=True)
            cleared = [dict(level=i) for i in range(1, 7)]
            stage = lesson(7, cleared)
            tighten(stage, 7271)
            stage.update(overall=1., direction=1., description="Old criteria")
            trainer.report.update(curriculum=stage, generation=234, current={"passed": 300},
                                  exams=[{"passed": 600}], best={"passed": 300}, bestGeneration=233)
            trainer.checkpoint()
            academy.save(folder / "best.pt", dict(format=academy.FORMAT, run=54, generation=233,
                                                   model=trainer.model.state_dict()))
            resumed = academy.Academy(folder)
            resumed.initialize()
            saved = academy.load(resumed.path)
            report = saved["report"]
            stage = report["curriculum"]
            self.assertEqual((stage["level"], stage["overall"], stage["direction"]), (7, .98, .98))
            self.assertEqual((stage["cleared"], stage["successes"], stage["practiceRadius"]), (cleared, 7271, 2.))
            self.assertEqual((report["generation"], report["exams"]), (234, []))
            for key in ("current", "best", "teacher", "baseline", "blind"):
                self.assertEqual(set(report[key]["proficiency"]), set(COMPONENTS))
            for key, weight in trainer.model.state_dict().items():
                self.assertTrue(torch.equal(saved["model"][key], weight))

    @unittest.skipUnless(torch.cuda.is_available(), "requires the neural CUDA environment")
    def test_fresh_gpu_checkpoint_resume_and_disjoint_training(self):
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()):
            root = Path(name)
            folder = root / "academy"
            folder.mkdir()
            (folder / "enabled").touch()
            (root / "neural").mkdir()
            legacy = root / "neural" / "training.pt"
            legacy.write_bytes(b"never load or overwrite")
            trainer = academy.Academy(folder)
            with patch.object(academy.secrets, "randbits", return_value=6517), \
                    patch.object(academy, "run_batch", wraps=academy.run_batch) as batches, \
                    patch.object(academy, "ready", return_value=False):
                trainer.run(False)
            collected = [call.args[0] for call in batches.call_args_list if call.kwargs.get("collect")]
            self.assertEqual(collected, [trainer.seed(2, 1)] * 2)
            self.assertNotIn(trainer.seed(1), collected)
            reward = trainer.report["reward"]
            self.assertEqual((reward["level"], reward["generation"]), (1, 1))
            self.assertEqual(set(reward["focus"]), set(COMPONENTS))
            self.assertEqual(reward["comparisons"], academy.ROLLOUT)
            self.assertTrue(0 <= reward["mean"] <= 1.)
            self.assertEqual(trainer.report["attempts"], academy.ROLLOUT)
            self.assertEqual(trainer.report["examples"], academy.UPDATES * academy.BATCH)
            self.assertEqual(trainer.report["generation"], 1)
            (folder / "paused").touch()
            resumed = academy.Academy(folder)
            resumed.run(True)
            self.assertEqual(resumed.run_id, trainer.run_id)
            self.assertEqual(resumed.report["history"], trainer.report["history"])
            self.assertEqual(resumed.report["reward"], reward)
            self.assertEqual(json.loads((folder / "status.json").read_bytes())["phase"], "paused")
            for a, b in zip(trainer.model.parameters(), resumed.model.parameters()):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(legacy.read_bytes(), b"never load or overwrite")
