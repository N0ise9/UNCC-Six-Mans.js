"""Check learned wall routes through rising and falling crossings."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_entry import _launch
from academy_feedback import measures
from academy_mechanics import Instruction, controls
from academy_passing import _bank_pose
from academy_suite import curriculum
from academy_wall_entry import ramp_pose
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import History


class WallEntryTests(TestCase):
    def test_ramp_forecast_sees_the_original_launch_without_widening_training_data(self):
        args = [a for i, (_, a) in enumerate(starts("wall", 6, 26122599, 108))
                if i in (37, 49, 74, 107)]
        player = untrained()
        decisions = Decisions(player, args)
        observations = []

        def act(states, indices):
            observations.append(states.copy())
            return decisions(states, indices)

        rows = episodes_batch(args, act)
        self.assertTrue(all(x.dtype == np.float32 for x in observations[1:]))
        for first, a, row in zip(observations[0], args, rows, strict=True):
            launch = _start(*a)[0].frame(0)
            self.assertLess(launch.me.pos[2], 30.)
            planned = _bank_pose(first)
            for field in ("pos", "vel"):
                np.testing.assert_allclose(getattr(planned.me, field), getattr(launch.me, field),
                                           rtol=0., atol=1.e-9)
            self.assertEqual(row["states"].dtype, np.float32)
            np.testing.assert_array_equal(row["states"][0], first.astype(np.float32))
            single = episode(*a, controls(player))
            np.testing.assert_array_equal(row["actions"], single["actions"])

    def test_forecast_reconstructs_the_flat_heading_before_the_ramp(self):
        cases = [a for _, a in starts("wall", 7, 26122626, 108)]
        for index in (41, 80, 88, 104):
            sim = _start(*cases[index])[0]
            observed = History("wall").observe(sim.neural_frame(0), dtype=np.float64)
            pose = _bank_pose(observed)
            original = sim._cars[0].get_state().rot_mat
            _, forecast = _launch(ramp_pose(pose))
            actual = forecast.get_state().rot_mat
            self.assertEqual(actual.forward.as_tuple(), original.forward.as_tuple())
            self.assertEqual(actual.as_angle().yaw, original.as_angle().yaw)

    def test_off_wall_jump_and_falling_cross_use_verified_approaches(self):
        skill = curriculum("wall")
        guide = Instruction(7, 2., 3)
        player = untrained()
        demos = [guide.demonstrate(a) for _, a in starts("wall", 7, 622526, 36)]
        player.entry_aim.fit("wall", demos, skill, FINAL)
        self.assertGreaterEqual(int(player.entry_aim.examples[1]), 24)
        args = [a for i, (_, a) in enumerate(starts("wall", 7, 622527, 81))
                if i in (55, 65)]
        with patch("academy_entry.approach", side_effect=AssertionError("Called teacher")):
            rows = episodes_batch(args, Decisions(player, args))
            result = measures(skill, FINAL, rows)[0]
            self.assertEqual(result["passed"], len(args), result)
            self.assertEqual({np.sign(row["states"][0, 19]) for row in rows}, {-1., 1.})
            self.assertTrue(any(row["success"] and row["actions"][:, 5].any() for row in rows))
            for a, row in zip(args, rows):
                single = episode(*a, controls(player))
                np.testing.assert_array_equal(single["actions"], row["actions"])
