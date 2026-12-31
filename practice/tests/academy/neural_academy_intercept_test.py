"""Check the learner's closing line on unseen, moving targets in RocketSim."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import controls
from academy_routes import ROUTES
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES


class InterceptTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("demo")
        cls.practice = [episode(*args) for _, args in starts("demo", 4, 243711, 27)]

    def test_learn_steering_on_moving_targets_and_transfer_without_a_teacher(self):
        learner = untrained()
        # Supply only throttle and boost. Steering must come from the fit.
        learner.prior[6, 1] = 1.
        route = ROUTES.index("demo")
        learner.routes.fit("demo", [dict(row, error=3.) for row in self.practice], self.skill, FINAL)
        self.assertEqual(int(learner.routes.examples[route]), 0)
        self.assertTrue(all(row["success"] for row in self.practice))
        args = [a for _, a in starts("demo", 7, 2412094, 18)]
        self.assertFalse(episode(*args[0], controls(learner))["success"])
        learner.routes.fit("demo", self.practice, self.skill, FINAL)
        self.assertGreaterEqual(int(learner.routes.examples[route]), 24)
        with patch("academy_episode._Proposal", side_effect=AssertionError("Used teacher")):
            rows = episodes_batch(args, Decisions(learner, args))
            single = episode(*args[0], controls(learner))
        np.testing.assert_array_equal(rows[0]["actions"], single["actions"])
        self.assertEqual(measures(self.skill, FINAL, rows)[0]["passed"], len(rows))
        self.assertTrue(any(.01 < abs(value - 1.) < .95 for value in single["actions"][:, 1]))

    def test_steer_into_crossing_motion_only_with_a_live_rival_in_the_lesson(self):
        learner = untrained()
        learner.routes.fit("demo", self.practice, self.skill, FINAL)
        x = self.practice[0]["states"][:1].repeat(6, axis=0)
        x[:, 22:24] = (0., .9)
        x[:, 25:27] = (0., 1.)
        x[:, 76:78] = (0., .15)
        x[:, 79] = .03
        x[1, 79] = -.03
        x[2, 93] = 1.  # Demolished.
        x[3, 94] = 0.  # Absent.
        x[4, 35] = 0.  # Airborne.
        x[5, OBJECTIVES["demo"][1]] = 0.
        actions = np.ones((6, 8), np.float32)
        learner.routes.steer(x, actions)
        self.assertLess(actions[0, 1], 1.)
        self.assertGreater(actions[1, 1], 1.)
        np.testing.assert_array_equal(actions[2:], 1.)
