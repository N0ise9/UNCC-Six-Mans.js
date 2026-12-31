"""Verify a retained ceiling dodge and the shot it creates on fresh fields."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_ceiling_aim import plan_ceiling
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class CeilingTests(TestCase):
    def test_vertical_contact_cannot_be_replaced_by_heading_alone(self):
        args = [a for _, a in starts("ceiling_shot", 7, 2026122513, 9)]
        rows = [episode(*a) for a in args]
        self.assertEqual(measures(curriculum("ceiling_shot"), FINAL, rows)[0]["passed"], 9)
        # Keep the drop, trim and throttle but delay the dodge by 4 ticks.
        # A shot over the bar must fail even if aimed straight.
        misses = 0
        for a, row in zip(args, rows):
            actions = row["actions"].copy()
            if not np.any(actions[:, 0] != 1.):
                continue
            dodge, = np.flatnonzero(actions[:, 5])
            actions[dodge + 4, [2, 5]] = actions[dodge, [2, 5]]
            actions[dodge, [2, 5]] = (1., 0.)
            stream = iter(actions)
            coast = np.array([[1., 1., 1., 1., 1., 0., 0., 0.]])
            replay = episode(*a, lambda x: next(stream, coast[0])[None])
            misses += not replay["success"] and replay["error"] <= 2.
        self.assertGreater(misses, 0)

    def test_learn_qualified_drops_and_transfer_the_flip_without_the_instructor(self):
        key = "ceiling_shot"
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("ceiling_aim.")}
        player.load_state_dict(_upgrade(old))
        aim = player.ceiling_aim
        skill = curriculum(key)
        rows = [episode(*a) for _, a in starts(key, 7, 585913, 36)]
        for change in (dict(success=False), dict(error=2.01), dict(stability=.1)):
            aim.fit([dict(r, **change) for r in rows], skill, FINAL)
        self.assertIsNone(plan_ceiling(player, rows[0]["states"][:1]))
        self.assertEqual(int(aim.examples), 0)
        aim.fit(rows+rows, skill, FINAL)
        self.assertGreaterEqual(int(aim.examples), 24)
        self.assertLessEqual(int(aim.examples), len(rows))
        frozen = {k: v.clone() for k, v in aim.state_dict().items()}
        args = [a for _, a in starts(key, 7, 876541, 18)]
        with patch("academy_ceiling.plan", side_effect=AssertionError("Teacher in exam")):
            results = episodes_batch(args, Decisions(player, args))
            serial = episode(*args[0], controls(player))
        self.assertGreaterEqual(measures(skill, FINAL, results)[0]["passed"], 17)
        np.testing.assert_array_equal(serial["actions"], results[0]["actions"])
        for name, value in aim.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[name]))
        for row in results:
            if row["success"]:
                hit, = np.flatnonzero(row["states"][:, 8])
                dodge, = np.flatnonzero(row["actions"][:, 5])
                self.assertFalse(row["states"][dodge, 35])
                self.assertTrue(0 < hit-dodge <= 7)
