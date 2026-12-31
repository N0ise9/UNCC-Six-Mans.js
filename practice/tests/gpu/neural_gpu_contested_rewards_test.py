"""No simulated touch, pickup or maneuver alone earns a contest bonus."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_contested_rewards import Feedback, _lane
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
                earned = feedback.step(f, controls)
                # A losing opponent can be charged a missed challenge.
                self.assertFalse(earned[:, :3].any(), area)
                self.assertFalse((earned > 0.).any(), area)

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
        torch.testing.assert_close(out[:, 0]*.12, out[:, 1]*.45)
        self.assertFalse(feedback.step(f, controls).any())
        f.scores[:, 1] = 1.
        cancelled = feedback.step(f, controls)
        self.assertAlmostEqual(float(out[0, 0]+cancelled[0, 0]), 0.)
        self.assertFalse(feedback.step(f, controls).any())
        f.scores.zero_()
        feedback.reset()
        self.assertFalse(feedback.step(f, controls).any())

    def test_shot_proxy_counts_ball_entering_goal_and_rejects_ceiling_rebound(self):
        f, _ = scene(n=3)
        f.ball[:, 1] = torch.tensor([5150., 5110., 3000.])
        f.ball[:, 4] = torch.tensor([200., 450., 1400.])
        f.ball[2, 2], f.ball[2, 5] = 1952., -600.
        self.assertEqual(_lane(f.ball, torch.tensor([1.])).flatten().tolist(), [True, True, False])

    def test_arrival_race_beats_nearest_car_and_reuses_gpu_forecast(self):
        f, controls = scene()
        # The farther car is driving at the free ball, the closer car is
        # facing and moving away. Both are outside control range.
        f.cars[:, 0, 0], f.cars[:, 1, 0] = -1050., 450.
        f.cars[..., 3] = 2100.
        f.cars[..., 9] = 1.
        f.cars[..., 14] = 1.
        f.ball[:, 3] = 300.
        feedback = Feedback(f, "kickoff")
        for i in range(19):
            f.touched.fill_(i == 0)
            reward = feedback.step(f, controls)
        self.assertTrue((reward[:, 0] > 0.).all())
        feedback.reset()
        obs = torch.zeros(2, 2, 22)
        obs[..., 21] = torch.tensor([.55, .4])
        for i in range(19):
            f.touched.fill_(i == 0)
            reward = feedback.step(f, controls, obs)
        torch.testing.assert_close(reward[:, 0], torch.full((2,), -.45*.4*.45/.65))

    def test_contest_boundary_subticks_and_causal_credit_for_mirrored_takers(self):
        f, controls = scene(size=2)
        f.cars[..., 0] = torch.tensor([-2048., 2048., 2048., -2048.])
        f.touch_tick = torch.zeros_like(f.touched)
        feedback = Feedback(f, "kickoff")
        obs = torch.zeros(2, 4, 22)
        for i in range(24):
            f.touched.zero_()
            f.touch_tick.zero_()
            if i == 5:
                # Only the original taker gets the missed-contest penalty,
                # even when a different car is now closer to the ball.
                f.cars[:, 0, 0] = 0.
                f.cars[:, 1, 0] = 1000.
                f.touched[:, 3] = 1.
                f.touch_tick[:, 3] = 1.
            if i == 7:
                f.touched[:, 1] = 1.
                f.touch_tick[:, 1] = torch.tensor([3., 4.])  # 18 ticks versus 19
            f.ball[:, 1] = -2200.
            feedback.step(f, controls, obs)
        reward = torch.zeros(24, 4)
        feedback.credit(reward, torch.tensor([0, 1, 4, 5]))
        self.assertFalse(reward[:5].any() or reward[6:].any())
        expected = torch.tensor([-.12*.45, -.45*.45, -.12*.45, -.45*.45-.135])
        torch.testing.assert_close(reward[5], expected)

    def test_early_goal_credits_impact_and_stall_never_credits_late_contact(self):
        f, controls = scene(size=2)
        feedback = Feedback(f, "kickoff")
        obs = torch.zeros(2, 4, 22)
        for i in range(90):
            f.touched.zero_()
            if i == 4:
                f.touched[0, 2] = 1.
            if i == 8:
                f.scores[0, 0] = 1.
            if i == 61:
                f.touched[1, 0] = 1.
            feedback.step(f, controls, obs)
        reward = torch.zeros(90, 4)
        feedback.credit(reward, torch.tensor([0, 1, 4, 5]))
        self.assertEqual(int(reward.count_nonzero()), 3)
        torch.testing.assert_close(reward[4], torch.tensor([.45, .12, 0., 0.]))
        self.assertAlmostEqual(float(reward[59, 2]), -.25)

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
        f.cars[0, 0, 0] = 280.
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

    def test_contested_advance_is_credited_at_impact_and_cancelled_by_rival_touch(self):
        f, controls = scene(size=2)
        f.cars[:, 0, 0] = -180.
        f.cars[:, 0, 3] = 800.
        f.cars[:, 2, 0] = 300.
        feedback = Feedback(f, "challenge")
        f.touched[:, 0] = 1.
        f.ball[:, 4] = 1000.
        self.assertFalse(feedback.step(f, controls).any())
        f.touched.zero_()
        for tick in range(5):
            f.ball[:, 1] += 65.
            f.touched[1, 2] = float(tick == 3)
            feedback.step(f, controls)
        reward = torch.zeros(6, 4)
        feedback.credit(reward, torch.tensor([0, 1, 4, 5]))
        self.assertEqual(int(reward.count_nonzero()), 1)
        self.assertAlmostEqual(float(reward[0, 0]), .12)

    def test_late_control_is_recognized_after_six_intervals(self):
        f, controls = scene()
        f.ball[:, 2] = 500.
        feedback = Feedback(f, "aerial")
        controls[:, 0, 5] = 1.
        f.cars[:, 0, 16] = 0.
        feedback.step(f, controls)
        f.touched[:, 0] = 1.
        f.cars[:, 0, 2] = 440.
        f.ball[:, 4] = 800.
        feedback.step(f, controls)
        f.touched.zero_()
        for i in range(7):
            f.ball[:, 1] += 45.
            if i == 6:
                f.cars[0, 0, 0] = 0.
                f.cars[0, 0, 1] = 200.
                f.cars[0, 0, 4] = 770.
            feedback.step(f, controls)
        reward = torch.zeros(9, 2)
        feedback.credit(reward, torch.tensor([0, 2]))
        self.assertEqual(int(reward.count_nonzero()), 1)
        self.assertAlmostEqual(float(reward[1, 0]), .4)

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
        reward = torch.zeros(11, 2)
        feedback.credit(reward, torch.tensor([0, 1]))
        self.assertEqual(int(reward.count_nonzero()), 2)
        self.assertEqual(reward[0, 0], reward[8, 1])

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
