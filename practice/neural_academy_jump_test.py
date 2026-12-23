"""Double-jump approach calibration, frozen predictions and simulator isolation."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_jump import TASK, _field, plan_jump
from academy_mechanics import Player, _upgrade, controls, curriculum, cases, practice_cases
from academy_model import Driver


class DoubleJumpTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("double_jump")
        cls.stage = dict(level=7, practiceRadius=2.)
        cls.rows = [episode("double_jump", 1, 71025+i, difficulty)
                    for difficulty in (.2, .85) for i in range(36)]

    def trained(self):
        model = Player(Driver(precision=True)).eval()
        model.jump_aim.fit(self.rows, self.skill, self.stage)
        return model

    def test_legacy_migration_failed_and_sparse_evidence_are_inert(self):
        model = Player(Driver(precision=True))
        legacy = {k: v for k, v in model.state_dict().items() if not k.startswith("jump_aim.")}
        model.load_state_dict(_upgrade(legacy))
        good = next(r for r in self.rows if r["success"] and r["error"] < 2.)
        bad = [dict(good, **change) for change in (dict(error=2.1), dict(success=False),
               dict(seconds=7.), dict(efficiency=.4), dict(stability=.4), dict(proposals=2))]
        model.jump_aim.fit(bad, self.skill, self.stage)
        self.assertEqual(int(model.jump_aim.count.sum()), 0)
        model.jump_aim.fit(self.rows[:10], self.skill, self.stage)
        self.assertIsNone(plan_jump(model, good["states"][:1]))

    def test_frozen_model_targets_only_double_jump_and_leaves_no_car(self):
        model = self.trained()
        frozen = Player(Driver(precision=True)).eval()
        frozen.load_state_dict(_upgrade(model.state_dict()))
        states = np.stack([row["states"][0] for row in self.rows])
        states[1, TASK] = 0.
        states[2, 35] = 0.
        pristine = states.copy()
        with patch("neural_attacks._double_jump", side_effect=AssertionError("Instructor during prediction")):
            plan = plan_jump(frozen, states)
            self.assertGreaterEqual(np.count_nonzero(plan.ticks), len(states)-3)
            self.assertFalse(_field().get_cars())
            np.testing.assert_array_equal(plan.steer, plan_jump(frozen, states).steer)
        np.testing.assert_array_equal(pristine, states)
        choices = np.tile(np.array([1., 1., 1., 1., 1., 1., 0., 0.]), (len(states), 1))
        original = choices.copy()
        plan.apply(states, choices, list(range(len(states))), 0)
        np.testing.assert_array_equal(choices[1:3], original[1:3])
        # Losing wheel contact ends the intervention, even if the learner
        # changed the launch during a retry. Never generate either jump.
        states[:, 35] = 0.
        original = choices.copy()
        plan.apply(states, choices, list(range(len(states))), 1)
        np.testing.assert_array_equal(choices, original)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, frozen.state_dict()[k]))

    def test_mixed_batch_matches_serial_and_cannot_award_a_jump_by_itself(self):
        model = self.trained()
        args = [("double_jump", 3, 187500, .98), ("dodge", 2, 187501, .27),
                ("double_jump", 1, 187502, .23)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor during evaluation")):
            batch = episodes_batch(args, Decisions(model, args))
            for case, row in zip(args, batch):
                single = episode(*case, controls(model))
                np.testing.assert_allclose(single["actions"], row["actions"], atol=1.e-5)

            def coast(states):
                nonlocal plan, tick
                if tick == 0:
                    plan = plan_jump(model, states)
                act = np.array([[2., 1., 1., 1., 1., 0., 0., 0.]])
                plan.apply(states, act, [0], tick)
                tick += 1
                return act
            tick, plan = 0, None
            result = episode(*args[0], coast)
            self.assertFalse(result["success"])
            self.assertFalse(result["actions"][:, 5].any())

    def test_practice_only_retains_short_run_ups(self):
        stage = dict(level=7, graduation=[])
        exam = list(cases("double_jump", 8843, 24, 7, None))
        practice = list(practice_cases("double_jump", 8843, stage))
        self.assertEqual(len(practice), len(exam))
        self.assertEqual([a for a, b in zip(practice, exam) if a != b],
                         [a for a in practice if a[1][-1] < .6])
        self.assertEqual([a[0] for a, b in zip(practice, exam) if a != b], [0, 1, 2])
        self.assertEqual(exam, list(cases("double_jump", 8843, 24, 7, None)))

    def test_learned_approach_aims_real_shots_on_unseen_short_and_long_starts(self):
        model = self.trained()
        # Supply only a throttle and two neutral jump requests. All steering
        # must come from the saved calibration and the projected trajectory.
        for level in (1, 5, 7):
            starts = [args for _, args in cases("double_jump", 91204+level, 18, level, None)]
            tick, plan = 0, None
            launches = np.full(len(starts), -1)
            def decide(states, indices):
                nonlocal tick, plan
                if tick == 0:
                    plan = plan_jump(model, states)
                act = np.tile([2., 1., 1., 1., 1., 0., 0., 0.], (len(states), 1))
                first = launches[indices]
                act[:, 5] = np.where(first < 0, tick >= 2, np.isin(tick-first, [1, 2, 4]))
                plan.apply(states, act, indices, tick)
                launches[np.array(indices)[(first < 0) & (act[:, 5] == 1)]] = tick
                tick += 1
                return act
            with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor called")):
                rows = episodes_batch(starts, decide)
            self.assertGreaterEqual(sum(r["success"] and r["error"] <= 2. for r in rows), 17)
