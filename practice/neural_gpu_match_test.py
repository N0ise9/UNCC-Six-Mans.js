"""Rules run on CPU as well. Native smoke tests require the optional CUDA build."""
from types import SimpleNamespace
import unittest

import torch

from gpu_actor import Actor
from gpu_fields import Fields, LIBRARY
from gpu_match import Clock, HZ, Matches, Rewards
from gpu_train import Rollout
from match_priorities import CONCEDE, GOAL, OPPONENT, RESULT


def arena():
    f = SimpleNamespace(n=3, c=4, device="cpu", cars=torch.zeros(3, 4, 19),
                        ball=torch.zeros(3, 9), scores=torch.zeros(3, 2), touched=torch.zeros(3, 4))
    f.ball[:, 2] = 92.75
    return f


class Rules(unittest.TestCase):
    def test_kickoff_goal_and_simultaneous_live_fields(self):
        f = arena()
        clock = Clock(f)
        f.touched[1, 2] = 1
        f.scores[2, 0] = 1
        delta, _, restart, done, _ = clock.advance(f)
        self.assertEqual(restart.tolist(), [False, False, True])
        self.assertFalse(done.any())
        self.assertEqual(clock.left.tolist(), [300*HZ, 300*HZ-1, 300*HZ-1])
        self.assertEqual(delta[2].tolist(), [1., 0.])
        f.touched.zero_()
        self.assertFalse(clock.advance(f)[0].any())
        self.assertEqual(clock.left.tolist(), [300*HZ, 300*HZ-2, 300*HZ-1])

    def test_live_zero_overtime_and_terminal_rewards(self):
        f = arena()
        clock = Clock(f)
        reward = Rewards(f)
        clock.kickoff.zero_()
        clock.left.fill_(1)
        f.ball[0, 2] = 600
        f.scores[2, 1] = 1
        delta, winner, restart, done, _ = clock.advance(f)
        self.assertEqual(done.tolist(), [False, False, True])
        self.assertEqual(clock.overtime.tolist(), [False, True, False])
        self.assertEqual(clock.left.tolist(), [0, 0, 300*HZ])
        paid = reward.step(f, delta, winner, restart, clock.kickoff)
        self.assertEqual(paid[2].tolist(), [-CONCEDE-RESULT]*2 + [GOAL+RESULT]*2)
        f.scores.zero_()
        f.scores[1, 0] = 1
        f.ball[0, 2] = 92.75
        _, winner, _, done, _ = clock.advance(f)
        self.assertEqual(done.tolist(), [False, True, False])
        self.assertEqual(winner[1].tolist(), [1., -1.])
        self.assertEqual(clock.overtime.tolist(), [True, False, False])

    def test_a_contest_is_not_a_possession_and_dribble_taps_do_not_stack(self):
        f = arena()
        reward = Rewards(f)
        mask = torch.zeros(f.n, dtype=torch.bool)
        def pay():
            return reward.step(f, f.scores, f.scores, mask, mask)
        f.touched.fill_(1.)
        self.assertFalse(torch.stack([pay() for _ in range(4)]).any())
        f.touched[:, :2] = 0.
        payments = torch.stack([pay() for _ in range(9)]).sum(0)
        self.assertTrue(torch.allclose(payments[:, :2], torch.full((3, 2), -OPPONENT)))
        self.assertFalse(payments[:, 2:].any())


@unittest.skipUnless(LIBRARY.is_file() and torch.cuda.is_available(), "Optional native CUDA simulator")
class Native(unittest.TestCase):
    def test_ground_boost_has_wheel_drive_only_with_fuel_and_retains_pedal(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(4, 1, 601) as f:
            # Matched off-center spawns don't cross a pad on the straight.
            self.assertTrue(torch.allclose(f.cars[:, 0, 0].abs(), f.cars.new_full((4,), 256.)))
            a = f.ball.new_zeros((4, 2, 8))
            a[:, 0, 0] = f.cars.new_tensor([-1., -.6, 0., 1.])
            a[:, 0, 6] = 1.
            for _ in range(10):
                f.step(a)
            self.assertTrue(torch.equal(f.pedal[:, 0], a[:, 0, 0]))
            self.assertTrue((f.cars[:, 0, 15] > 0.).all())
            self.assertTrue((f.cars[:, 0, 4] > 1200.).all())
            self.assertLess(f.cars[:, 0, 4].std().item(), 1.)
            for _ in range(10):
                f.step(a)
            self.assertFalse(f.cars[:, 0, 15].any())
            self.assertTrue(torch.equal(f.pedal[:, 0], a[:, 0, 0]))
            braking, partial, coast, forward = f.cars[:, 0, 4].tolist()
            self.assertLess(max(braking, partial), coast)
            self.assertLess(coast, forward)

    def test_real_jump_touches_goal_and_restart_against_rocketsim(self):
        from gpu_compare import compare
        result = compare()
        for sample in result["jump"].values():
            self.assertLess(sample["maxError"], 2.)
            self.assertLess(sample["maxUpDegrees"], .1)
            self.assertEqual(sample["groundDisagreements"], 0)
        shots = result["shots"]
        for shot in shots["attempts"]:
            self.assertIsNotNone(shot["cpuTouch"])
            self.assertEqual(shot["gpuTouch"], shot["cpuTouch"])
        # Only the early burn is a stable goal in both engines. Report
        # the later one in diagnostics without requiring the mismatch.
        early = shots["attempts"][0]
        self.assertEqual(early["cpuScore"], (1, 0))
        self.assertEqual(early["gpuScore"], (1, 0))
        self.assertLessEqual(abs(early["cpuGoal"] - early["gpuGoal"]), 1)
        self.assertTrue(shots["kickoffPreserved"])
        self.assertTrue(shots["newMatchCleared"])

    def test_drive_and_reset_on_one_field(self):
        with torch.cuda.stream(torch.cuda.Stream()), Fields(4, 1, 17) as f:
            self.assertTrue((f.cars[:, 0, 1] < 0).all())
            self.assertTrue((f.cars[:, 1, 1] > 0).all())
            self.assertTrue((f.cars[:, 0, 10] > .5).all())
            self.assertTrue((f.cars[:, 1, 10] < -.5).all())
            with self.assertRaises(ValueError):
                f.step(torch.zeros((4, 2, 7), device=f.device))
            a = f.ball.new_zeros((4, 2, 8))
            a[:, 0, 0] = a[:, 0, 6] = 1.
            for _ in range(12):
                f.step(a)
            # Center and diagonal spawns cross a small boost pad. Account
            # for the actual pickup rather than assuming only consumption.
            picked = (f.pads[:, :28] > 0).sum(-1)
            self.assertTrue((picked > 0).any())
            spent = 33.33 + picked * 12 - f.cars[:, 0, 15]
            self.assertTrue(((spent > 25.) & (spent < 28.)).all())
            self.assertTrue((f.pedal[:, 0] == 1.).all())
            self.assertTrue((f.cars[:, 0, 4] > 600.).all())
            before = f.cars.clone()
            f.reset(torch.tensor([2, 0, 1, 0], device=f.device, dtype=torch.uint8),
                    torch.arange(4, device=f.device))
            self.assertTrue(torch.equal(f.cars[1::2], before[1::2]))
            self.assertTrue((f.cars[::2, :, 3:6].abs() < 5.).all())

    def test_graph_sampling_update_and_continuity(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            for team in (1, 2, 3):
                with self.subTest(team=team), Fields(8, team, 888) as f:
                    actor = Actor(0, f.device, None)
                    game = Matches(f, actor, 888)
                    rollout = Rollout(game, 8)
                    metrics = rollout.train()
                    self.assertEqual(metrics["decisions"], 8*8*2*team)
                    self.assertFalse(torch.equal(rollout.batch.action[0], rollout.batch.action[1]))
                    end = game.x.clone()
                    rollout.train()
                    self.assertTrue(torch.equal(end, rollout.batch.x[0]))
                    self.assertEqual(actor.driver.steps, 2)
                    self.assertTrue(f._buffer.isfinite().all())


if __name__ == "__main__":
    unittest.main()
