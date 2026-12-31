"""Physics forecasts use the driver's observable state and proposed actions."""
from dataclasses import replace
from unittest import TestCase

from academy_episode import _start, episode
from academy_feedback import measures
from academy_finishing import _reset, refine
from academy_suite import curriculum
from arena import Controls


class RefineTests(TestCase):
    def test_strict_forecast_cannot_invent_a_jump_or_change_control_timing(self):
        sim, _, _ = _start("power_shot", 1, 4, 1.)
        frame = sim.neural_frame(0)
        path = [Controls(1., steer=float(i < 3), jump=3 <= i < 6, boost=i < 10) for i in range(18)]
        grounded = [replace(cmd, jump=False) for cmd in path]
        self.assertIsNone(refine(frame, "power_shot", [(grounded, -.9)], strict=True))
        calibrated = refine(frame, "power_shot", [(path, -.9)], strict=True)
        self.assertIsNotNone(calibrated)
        self.assertEqual([replace(a, steer=b.steer) for a, b in zip(calibrated, path)], path)
        self.assertEqual([i for i, cmd in enumerate(calibrated) if cmd.steer], [0, 1, 2])
        self.assertEqual(sim.neural_frame(0), frame)

    def test_forecast_starts_with_observed_ball_spin(self):
        sim, _, _ = _start("hook_shot", 1, 279, 1.)
        frame = replace(sim.neural_frame(0), spin=(2., -4., 1.))
        arena, _ = _reset(frame)
        self.assertEqual(arena.ball.get_state().ang_vel.as_tuple(), frame.spin)

    def test_high_launches_and_lateral_crosses_reach_goal_at_final_limits(self):
        # Regression starts previously failing full-speed contact, precision
        # or uncontested arrival. Every case still uses the normal field.
        for key, size, seeds in (
            ("power_shot", 1, (4, 57, 118, 141)),
            ("flip_shot", 1, (69, 179)),
            ("hook_shot", 1, (197, 279)),
            ("hook_shot", 3, (70579367962, 70579367988)),
            ("chip_shoot", 2, (70579367984, 70579367994)),
        ):
            for seed in seeds:
                with self.subTest(key=key, seed=seed):
                    row = episode(key, size, seed, 1.)
                    result = measures(curriculum(key), dict(level=7, practiceRadius=2.), [row])[0]
                    self.assertEqual(result["passed"], 1, result)
