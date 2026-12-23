"""Verify Speed Flip learning, mirrored controls and sustained landing precision."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, Player, _upgrade, cases, controls, practice_cases
from academy_model import Driver
from academy_speed_flip import TASK, plan_sprint
from academy_suite import curriculum


class SpeedFlipTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("speed_flip")
        cls.stage = dict(level=7, practiceRadius=2., graduation=[])
        instructor = Instruction(7, 2., 2)
        cls.rows = [instructor.demonstrate(args) for seed in range(1740, 1743)
                    for _, args in practice_cases("speed_flip", seed, cls.stage)]

    def test_old_weights_and_failed_examples_cannot_activate_the_calibration(self):
        model = Player(Driver(precision=True))
        weights = {k: v for k, v in model.state_dict().items() if not k.startswith("speed_flip.")}
        model.load_state_dict(_upgrade(weights))
        head, good = model.speed_flip, self.rows[0]
        bad = [dict(good, **change) for change in (
            dict(success=False), dict(error=2.01), dict(efficiency=.4), dict(stability=.4),
            dict(proposals=2), dict(seconds=7.))]
        head.fit(bad, self.skill, self.stage)
        self.assertEqual(int(head.examples), 0)
        initial = good["states"][:1].copy()
        head.fit(self.rows[:24], self.skill, self.stage)
        self.assertIsNone(plan_sprint(model, initial))
        head.fit(self.rows[24:], self.skill, self.stage)
        plan = plan_sprint(model, initial)
        self.assertIsNotNone(plan)
        # A missed takeoff must not trigger a dodge by time alone.
        actions = np.full((1, 8), .25)
        plan.apply(initial, actions, [0], int(plan.run[0])+2)
        self.assertTrue((actions == .25).all())
        initial[:, TASK] = 0
        self.assertIsNone(plan_sprint(model, initial))
        plan.apply(initial, actions, [0], 0)
        self.assertTrue((actions == .25).all())

    def test_saved_policy_handles_unseen_approaches_without_the_instructor(self):
        model = Player(Driver(precision=True))
        model.speed_flip.fit(self.rows, self.skill, self.stage)
        frozen = Player(Driver(precision=True)).eval()
        frozen.load_state_dict(model.state_dict())
        args = [args for level in range(1, 8)
                for _, args in cases("speed_flip", 532+level, 9, level, None)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor during assessment")):
            rows = episodes_batch(args, Decisions(frozen, args))
            for i in (0, 32, 62):
                single = episode(*args[i], controls(frozen))
                np.testing.assert_allclose(single["actions"], rows[i]["actions"], atol=1.e-5)
        grade, _ = measures(self.skill, self.stage, rows)
        self.assertGreaterEqual(grade["passed"], 62)
        launches, sides = set(), set()
        for row in rows:
            if not row["success"]:
                continue
            a = row["actions"]
            jump, dodge = np.flatnonzero(a[:, 5])
            launches.add(jump)
            sides.add(np.sign(a[dodge, 3]-1))
            self.assertTrue(row["states"][-6:, 35].all())
        self.assertGreater(len(launches), 1)
        self.assertEqual(sides, {-1, 1})

    def test_veering_after_a_clean_touchdown_loses_precision(self):
        args = ("speed_flip", 1, 9625, .75)
        clean = episode(*args)
        self.assertTrue(clean["success"])
        self.assertLess(clean["error"], 2.)
        late = clean["actions"].copy()
        late[-4:, 1] = 2.
        stream = iter(late)
        result = episode(*args, lambda _: next(stream)[None])
        self.assertGreater(result["error"], 2.)
        self.assertEqual(measures(self.skill, self.stage, [result])[0]["passed"], 0)
