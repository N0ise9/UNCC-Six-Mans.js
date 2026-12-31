"""Ground shooting must transfer from qualified practice to unseen starts."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import _upgrade, controls
from academy_replay import Recording, frames
from academy_shooting import plan_shots
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES


class ShootingTests(TestCase):
    def test_old_checkpoint_and_unqualified_practice_do_not_enable_shot_planning(self):
        p = untrained()
        old = {k: v for k, v in p.state_dict().items() if not k.startswith("shooting.")}
        p.load_state_dict(_upgrade(old))
        row = episode("ground", 1, 7, .75)
        self.assertTrue(row["success"])
        bad = [dict(row, **change) for change in (
            dict(success=False), dict(error=2.01), dict(seconds=7.), dict(stability=.49),
            dict(efficiency=.49), dict(proposals=2))]
        p.shooting.fit(bad, curriculum("ground"), FINAL)
        self.assertEqual(int(p.shooting.examples), 0)
        self.assertIsNone(plan_shots(p, row["states"][:1]))

    def test_frozen_policy_aims_unseen_shots_and_records_separate_flight(self):
        p = untrained()
        skill = curriculum("ground")
        demos = [episode("ground", 1, i, i/32) for i in range(32)]
        p.shooting.fit(demos, skill, FINAL)
        self.assertGreaterEqual(int(p.shooting.examples), 24)
        saved = untrained()
        saved.load_state_dict(p.state_dict())
        state = demos[0]["states"][:1].copy()
        state[0, OBJECTIVES["ground"][1]] = 0
        self.assertIsNone(plan_shots(saved, state))
        rec = Recording(2)
        args = [("ground", 2, 116, .6), ("ground", 3, 22, .9), ("ground", 1, 100, .02)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")):
            rows = episodes_batch(args, Decisions(saved, args), recordings={0: rec}, diagnose=True)
            single = episode(*args[0], controls(saved))
        self.assertEqual(measures(skill, FINAL, rows)[0]["passed"], len(args))
        self.assertNotIn("approach", rows[0])
        np.testing.assert_allclose(single["actions"], rows[0]["actions"], atol=1e-5)
        self.assertEqual(frames(rec.finished())[-1][1][8], 1)
        self.assertTrue(rec.shot["scored"])
        self.assertGreater(rec.shot["points"][-1][1], 5120.)
        self.assertLessEqual(len(rec.shot["points"]), 90)
