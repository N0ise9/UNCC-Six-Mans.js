"""No simulated touch, pickup or maneuver alone earns a contest bonus."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_contested_rewards import Feedback
from gpu_observations import PADS

AREAS = ("kickoff", "defense", "challenge", "boost", "dribble", "shooting", "aerial", "passing")


def scene(size=1, n=2, device="cpu"):
    c = size*2
    f = SimpleNamespace(n=n, c=c, device=device, ball=torch.zeros(n, 9, device=device),
                        cars=torch.zeros(n, c, 19, device=device), pads=torch.zeros(n, 34, device=device),
                        touched=torch.zeros(n, c, device=device), scores=torch.zeros(n, 2, device=device))
    f.ball[:, 2] = 93.
    f.cars[..., 0] = 3300.
    f.cars[..., 2] = 17.
    f.cars[..., 16] = 1.
    return f, torch.zeros(n, c, 8, device=device)


class FeedbackChecks(TestCase):
    def test_passive_or_accidental_touch_never_earns_anything(self):
        for area in AREAS:
            f, controls = scene(size=3)
            feedback = Feedback(f, area)
            f.touched[:, 0] = 1.
            self.assertFalse(feedback.step(f, controls).any(), area)
            f.touched.zero_()
            for _ in range(25):
                self.assertFalse(feedback.step(f, controls).any(), area)

    def test_first_contact_can_win_or_lose_only_after_the_exit(self):
        f, controls = scene(size=2)
        feedback = Feedback(f, "kickoff")
        f.touched[:, 0] = 1.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        f.ball[0, 1], f.ball[1, 1] = 2200., -2200.
        for _ in range(17):
            self.assertFalse(feedback.step(f, controls).any())
        out = feedback.step(f, controls)
        self.assertGreater(out[0, 0], 0.)
        self.assertLess(out[1, 0], 0.)
        torch.testing.assert_close(out[:, 0], out[:, 1])
        self.assertFalse(feedback.step(f, controls).any())
        f.scores[:, 1] = 1.
        cancelled = feedback.step(f, controls)
        self.assertAlmostEqual(float(out[0, 0]+cancelled[0, 0]), 0.)
        self.assertFalse(feedback.step(f, controls).any())
        f.scores.zero_()
        feedback.reset()
        self.assertFalse(feedback.step(f, controls).any())

    def test_shot_needs_flight_and_untouched_goal_to_upgrade_and_is_capped(self):
        f, controls = scene()
        feedback = Feedback(f, "shooting")
        f.touched[:, 0] = 1.
        f.ball[:, 1], f.ball[:, 4] = 2900., 1800.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        f.ball[:, 1] = 3250.
        out = feedback.step(f, controls)
        self.assertTrue((out[:, 0] > 0.).all())
        self.assertFalse(feedback.step(f, controls).any())
        f.touched[1, 1] = 1.
        f.scores[:, 0] = 1.
        finish = feedback.step(f, controls)
        self.assertGreater(finish[0, 0], 0.)
        self.assertAlmostEqual(float(finish[0, 0]+out[0, 0]), .6)
        self.assertFalse(finish[1, 0])
        self.assertFalse(feedback.step(f, controls).any())

    def test_save_requires_a_real_threat_and_a_sustained_clearance(self):
        f, controls = scene(n=3)
        f.ball[:, 1], f.ball[:2, 4] = -3200., -1300.
        feedback = Feedback(f, "defense")
        f.touched[:, 0] = 1.
        f.ball[:, 4] = 900.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        for _ in range(3):
            f.ball[:, 1] += 60.
            self.assertFalse(feedback.step(f, controls).any())
        f.ball[:, 1] += 60.
        f.ball[1, 4] = -1300.
        out = feedback.step(f, controls)
        self.assertGreater(out[0, 0], 0.)
        self.assertFalse(out[1:].any())

    def test_only_a_live_contest_with_a_useful_exit_counts(self):
        f, controls = scene(n=3)
        feedback = Feedback(f, "challenge")
        f.cars[:2, 1, :2] = 0.
        f.touched[:, 0] = 1.
        f.ball[:, 4] = 1200.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        f.cars[:, 1, 0] = 3300.
        for _ in range(9):
            f.ball[:, 1] += 165.
            f.ball[1, 1] = 0.
            out = feedback.step(f, controls)
        self.assertGreater(out[0, 0], 0.)
        self.assertFalse(out[1:].any())

    def test_pickup_checks_nearby_cooldown_and_net_fuel_gain_then_conversion(self):
        f, controls = scene(n=5)
        f.cars[:, 0, 0] = -1024.
        f.cars[:, 0, 15] = 7.
        f.cars[4, 0, 18] = 1.
        feedback = Feedback(f, "boost")
        f.cars[:, 0, 15] = 17.
        f.cars[1, 0, 15] = 5.
        f.pads[:3, PADS.index((-1024, 0))] = 3.97
        f.pads[3, 0] = 3.97
        f.cars[2, 0, 0] = 0.
        f.cars[4, 0, 18] = 0.
        controls[..., 6] = 1.
        self.assertFalse(feedback.step(f, controls).any())
        f.ball[:, 1], f.ball[:, 4] = 2800., 1800.
        f.touched[:, 0] = 1.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        f.ball[:, 1] += 330.
        out = feedback.step(f, controls)
        self.assertGreater(out[0, 0], 0.)
        self.assertFalse(out[1:].any())

    def test_carry_requires_uninterrupted_progress_under_pressure(self):
        f, controls = scene(n=3)
        feedback = Feedback(f, "dribble")
        f.cars[:2, 1, 0] = 320.
        f.cars[:, 0, 0] = 0.
        f.ball[:, 4] = 650.
        f.cars[:, 0, 4] = 650.
        total = torch.zeros_like(f.touched)
        for tick in range(25):
            f.touched[:, 0] = float(tick == 0)
            f.touched[1, 1] = float(tick == 4)
            f.ball[:, 1] = tick*45.
            f.cars[:, 0, 1] = tick*45.-115.
            total += feedback.step(f, controls)
        self.assertAlmostEqual(float(total[0, 0]), .45)
        self.assertFalse(total[1:].any())

    def test_airborne_contact_requires_takeoff_height_and_useful_follow_through(self):
        f, controls = scene(n=4)
        f.ball[:, 2] = 500.
        feedback = Feedback(f, "aerial")
        controls[:3, 0, 5] = 1.
        f.cars[:, 0, 16] = 0.
        f.touched[1, 1] = 1.
        self.assertFalse(feedback.step(f, controls).any())
        controls.zero_()
        f.touched.zero_()
        f.touched[:, 0] = 1.
        f.cars[:, 0, 2] = 440.
        f.cars[2, 0, 2] = 60.
        f.ball[:, 4] = 1500.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        for _ in range(9):
            f.ball[:, 1] += 145.
            out = feedback.step(f, controls)
        self.assertGreater(out[0, 0], 0.)
        self.assertFalse(out[1:].any())

    def test_pass_needs_directed_travel_and_control_by_another_teammate(self):
        f, controls = scene(size=2, n=3)
        feedback = Feedback(f, "passing")
        f.touched[:, 0] = 1.
        f.ball[:, 3] = 1200.
        f.ball[2, 3] = -1200.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        for _ in range(7):
            f.ball[:, 0] += 80.
            self.assertFalse(feedback.step(f, controls).any())
        f.touched[:, 1] = 1.
        f.touched[1, 2] = 1.
        f.cars[:, 1, 0] = 570.
        f.ball[:, 3] = 350.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        self.assertFalse(feedback.step(f, controls).any())
        out = feedback.step(f, controls)
        self.assertGreater(out[0, 0], 0.)
        self.assertEqual(out[0, 0], out[0, 1])
        self.assertFalse(out[1:].any())

    @skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_cuda_graph_replay_observes_new_data_and_clear_state_between_trials(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            f, controls = scene(size=3, device="cuda")
            for area in AREAS:
                feedback = Feedback(f, area)
                for _ in range(3):
                    feedback.step(f, controls)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    out = feedback.step(f, controls)
                feedback.reset()
                f.touched[:, 0] = 1.
                graph.replay()
                self.assertFalse(out.any(), area)
                f.touched.zero_()
                if area == "kickoff":
                    f.ball[:, 1] = 2200.
                    for _ in range(18):
                        graph.replay()
                    self.assertTrue((out[:, 0] > 0.).all())
                    feedback.reset()
                    graph.replay()
                    self.assertFalse(out.any())
                    f.ball[:, 1] = 0.
