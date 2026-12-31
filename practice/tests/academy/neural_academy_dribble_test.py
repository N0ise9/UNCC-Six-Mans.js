"""Verify distinct carry and bounce calibrations in the actual Academy player."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_decisions import Decisions
from academy_dribble import DRIBBLES
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import _upgrade
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES


class DribbleTests(TestCase):
    def test_old_checkpoints_start_empty_and_failed_runs_never_calibrate(self):
        policy = untrained()
        old = {k: v for k, v in policy.state_dict().items() if not k.startswith("dribble.")}
        policy.load_state_dict(_upgrade(old))
        for key in DRIBBLES:
            demo = episode(key, 1, 37, .5)
            self.assertTrue(demo["success"])
            bad = [dict(demo, **edit) for edit in (
                dict(success=False), dict(error=2.01), dict(seconds=7.), dict(efficiency=.49),
                dict(stability=.49), dict(proposals=2))]
            policy.dribble.fit(key, bad, curriculum(key), FINAL)
        self.assertFalse(policy.dribble.examples.any())

    def test_learned_inputs_transfer_to_fresh_drops_and_mixed_team_sizes(self):
        p = untrained()
        for key in DRIBBLES:
            rows = [episode(key, 1, i, i/80) for i in range(26)]
            p.dribble.fit(key, rows, curriculum(key), FINAL)
            self.assertGreaterEqual(int(p.dribble.examples[DRIBBLES.index(key)]), 24)
        frozen = untrained()
        frozen.load_state_dict(p.state_dict())
        for key in DRIBBLES:
            args = [(key, 1+i%3, 791+i, i/8) for i in range(9)]
            with patch("academy_episode._Proposal", side_effect=AssertionError("Exam used instructor")):
                trials = episodes_batch(args, Decisions(frozen, args))
            self.assertEqual(measures(curriculum(key), FINAL, trials)[0]["passed"], len(args))
            # Neither airborne play nor another lesson may use these controls.
            x = np.repeat(trials[-1]["states"][:1], 3, axis=0)
            x[1, 35] = 0
            x[2, OBJECTIVES[key][0]] = 0
            choices = np.zeros((3, 8))
            frozen.dribble.apply(x, choices)
            self.assertTrue(choices[0].any())
            self.assertFalse(choices[1:].any())
