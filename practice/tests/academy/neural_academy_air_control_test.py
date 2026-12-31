"""Verify real airborne recoveries and independent control on unseen launches."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_air_control_aim import plan_air_control
from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class AirControlTests(TestCase):
    def test_fit_only_verified_flights_and_transfer_to_fresh_launches(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("air_control_aim.")}
        player.load_state_dict(_upgrade(old))
        skill, model = curriculum("air_control"), player.air_control_aim
        demos = [dict(episode(*a), proposals=1) for _, a in starts("air_control", 1, 874199, 36)]
        observation = demos[0]["states"][:1]
        bad = [dict(row, **changed) for row in demos for changed in
               (dict(success=False), dict(proposals=2), dict(error=2.1), dict(stability=.1),
                dict(efficiency=.1), dict(seconds=10.))]
        model.fit(bad, skill, FINAL)
        self.assertIsNone(plan_air_control(player, observation))
        self.assertEqual(int(model.examples), 0)
        model.fit(demos+demos, skill, FINAL)
        self.assertGreaterEqual(int(model.examples), 24)
        self.assertLessEqual(int(model.examples), len(demos))
        self.assertTrue((model.weights.abs().sum(dim=1) > 0).all())
        frozen = {k: v.clone() for k, v in model.state_dict().items()}
        args = [a for level in (1, 4, 7) for _, a in starts("air_control", level, 254975, 9)]
        with patch("academy_air_control_aim.demonstrate", side_effect=AssertionError("Used teacher")):
            trials = episodes_batch(args, Decisions(player, args))
            single = episode(*args[-1], controls(player))
        np.testing.assert_array_equal(single["actions"], trials[-1]["actions"])
        self.assertGreaterEqual(measures(skill, FINAL, trials)[0]["passed"], 26)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(frozen[name], value))
        for row in trials:
            if row["success"]:
                inputs = row["actions"]
                self.assertTrue((inputs[:, 4] != 1.).any())
                self.assertGreaterEqual(inputs[:, 6].sum(), 2)
                self.assertFalse((row["states"][:, 35]).any())
        incorrect = np.repeat(observation, 3, axis=0)
        incorrect[0, 35] = 1.
        incorrect[1, 36] = 1.
        incorrect[2, 8] = 1.
        self.assertIsNone(plan_air_control(player, incorrect))

    def test_inverted_crossing_passes_need_a_choice_of_roll_and_burn(self):
        skill = curriculum("air_control")
        player = untrained()
        demos = [dict(episode(*a), proposals=1) for _, a in starts("air_control", 1, 874199, 36)]
        player.air_control_aim.fit(demos, skill, FINAL)
        # These independent pressure starts include hard crosses to each side
        # where the shortest roll can send the nose away from the intercept.
        pressure = [a for group, a in starts("air_control", 7, 4567, 1800) if group == 2]
        args = [pressure[i] for i in (13, 258, 295, 350, 449)]
        with patch("academy_air_control_aim.demonstrate", side_effect=AssertionError("Used teacher")):
            trials = episodes_batch(args, Decisions(player, args))
        result = measures(skill, FINAL, trials)[0]
        self.assertEqual(result["passed"], len(args), result)
        sides = set()
        for row in trials:
            x = row["states"][0]
            self.assertLess(x[30], 0.)
            sides.add(np.sign(x[9]))
            self.assertTrue((row["actions"][:, 4] != 1.).any())
            self.assertGreaterEqual(row["actions"][:, 6].sum(), 2)
        self.assertEqual(sides, {-1, 1})
