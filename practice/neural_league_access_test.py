"""Shaping checks using the same field encoder and discount as the league."""
from math import cos, pi, sin
from types import SimpleNamespace
from unittest import TestCase

import torch

from gpu_actor import GAMMA
from gpu_league import Reward
from gpu_observations import observe
from league_access import potential
from league_senses import DeviceSenses
from match_policy import BASE_WIDTH


UP = pi/2
RIVAL = (0, 2800, -UP, 0)


def observations(ball, *players):
    cars = torch.zeros(1, len(players), 19)
    for i, (x, y, yaw, speed) in enumerate(players):
        car = cars[0, i]
        car[:3] = torch.tensor([x, y, 17.])
        car[9:11] = torch.tensor([cos(yaw), sin(yaw)])
        car[3:5] = car[9:11]*speed
        car[14:18] = torch.tensor([1., 33., 1., 1.])
    bx, by, vx, vy = ball
    balls = torch.tensor([[bx, by, 93., vx, vy, 0., 0., 0., 0.]])
    x = observe(cars, balls, torch.zeros(1, 34), torch.zeros(1, len(players), 8))
    DeviceSenses(cars).write(x, cars, balls)
    return x


class LeagueAccessTest(TestCase):
    def test_same_ball_path_diverging_intercepts(self):
        # Both cars hold speed for 1.4 seconds, but one starts turning away.
        # Neither touches the rolling ball. Compare the entire discounted
        # change, including the cost of taking that long to get there.
        left, right, balls = [(0., -2100., UP, 1300.)], [(0., -2100., UP, 1300.)], []
        for tick in range(22):
            balls.append((0., 300.+350*tick/15, 0., 350.))
            if tick:
                for path, angle in ((left, UP), (right, UP-.1*tick)):
                    x, y, _, speed = path[-1]
                    path.append((x+speed*cos(angle)/15, y+speed*sin(angle)/15, angle, speed))
        for path, correct in ((left, True), (right, False)):
            frames = torch.cat([observations(b, car, RIVAL) for b, car in zip(balls, path, strict=True)])
            score = potential(frames)[:, 0]
            gain = GAMMA*score[1:]-score[:-1]
            total = (gain*GAMMA**torch.arange(len(gain))).sum().item()
            if correct:
                self.assertAlmostEqual(3*frames[-1, 0, 21].item(), .7, places=4)
                self.assertGreater(total, 0.)
            else:
                self.assertEqual(frames[-1, 0, 21], 1.)
                self.assertLess(total, -.15)

    def test_missed_challenge_still_has_recovery_signal_at_eta_limit(self):
        ball = (0, -1500, 0, -2200)
        frames = torch.cat([observations(ball, car, RIVAL) for car in (
            (0, 600, UP, 1200), (0, 600, -UP, 1200), (0, -700, -UP, 1200))])
        self.assertTrue((frames[:, 0, 21] == 1.).all())
        self.assertTrue((frames[:, 0, 27] == 1.).all())
        lost, turned, recovering = potential(frames)[:, 0]
        self.assertGreater(turned, lost)
        self.assertGreater(recovering, turned)

    def test_distant_route_has_direction_even_without_threat(self):
        frames = torch.cat([observations((0, 4900, 0, 0), (0, -2400, angle, 1800), RIVAL)
                            for angle in (UP, 0, -UP)])
        self.assertTrue((frames[:, 0, 21] == 1.).all())
        toward, across, away = potential(frames)[:, 0]
        self.assertGreater(toward, across)
        self.assertGreater(toward, away)

    def test_no_reward_for_repeated_circles_or_waiting(self):
        values = potential(torch.cat([
            observations((0, 200, 0, 0), (1800*cos(t), 200+1800*sin(t), t+UP, 1200), RIVAL)
            for t in (0., UP, pi, -UP)]))
        self.assertTrue((values > 0.).all())
        self.assertTrue(((GAMMA*values.roll(-1, 0)-values).sum(0) < 0.).all())
        self.assertTrue((GAMMA*values-values <= 0.).all())

    def test_credit_carries_between_windows_and_cancels_at_each_fields_restart(self):
        seats = ((0, -1800, UP, 1000), (200, -3400, UP, 0), (0, 900, -UP, 1100), RIVAL)
        shot = observations((100, 350, 0, -2000), *seats)
        play = observations((100, 350, 0, 450), *seats)
        reward = Reward(SimpleNamespace(scores=torch.zeros(2, 2), ball=torch.zeros(2, 9)))
        x = torch.cat((shot, play))
        gain = reward.access_change(x, torch.tensor([False, False]))
        torch.testing.assert_close(gain, GAMMA*potential(x).repeat_interleave(2, -1))
        # A new observation on a restarted field belongs to the next play.
        gain += GAMMA*reward.access_change(x.flip(0), torch.tensor([True, False]))
        torch.testing.assert_close(gain[0], torch.zeros(4))
        torch.testing.assert_close(gain[1:], GAMMA**2*potential(shot).repeat_interleave(2, -1))
        gain += GAMMA**2*reward.access_change(x, torch.tensor([True, True]))
        torch.testing.assert_close(gain, torch.zeros_like(gain))
        self.assertFalse(reward.access.any())

    def test_holding_coverage_beats_running_through_goal_and_accessible_save_beats_both(self):
        frames = torch.cat([observations((0, -2450, 0, -2400), car, RIVAL) for car in (
            (0, -4700, 0, 2000), (0, -4700, 0, 0), (0, -2700, UP, 1000))])
        leaving, holding, blocking = potential(frames)[:, 0]
        self.assertGreater(holding, leaving)
        self.assertGreater(blocking, holding)

    def test_second_and_third_commit_add_no_access_and_can_expose_goal(self):
        ball, first = (0, 300, 0, 0), (0, -350, UP, 1400)
        marker, guard = (0, 750, -UP, 1000), (0, -3800, UP, 0)
        for extra in ((), ((3100, 1200, -UP, 0),)):
            rivals = (marker, RIVAL, *extra)
            cover = observations(ball, first, guard, *extra, *rivals)
            same = observations(ball, first, first, *extra, *rivals)
            self.assertGreater(potential(cover)[0, 0], potential(same)[0, 0])
            # Dropping the duplicate seat must not remove any earned credit.
            same[0, 1, BASE_WIDTH+36] = 1.
            torch.testing.assert_close(potential(same), potential(observations(
                ball, first, first, *extra, *rivals)))

    def test_team_mirror_left_right_and_episode_masks(self):
        for size in (1, 2, 3):
            ball = (400, -2100, -200, -1700)
            blue = ((800, -3500, UP, 400), (-1500, -800, .3, 1300), (1500, 1500, .8, 900))[:size]
            orange = (RIVAL, (1100, -1300, -.8, 1800), (900, 1500, .5, 120))[:size]
            original = observations(ball, *blue, *orange)
            rotated = observations(tuple(-v for v in ball),
                                   *((-x, -y, yaw+pi, v) for x, y, yaw, v in orange+blue))
            mirror = observations((-400, -2100, 200, -1700),
                                  *((-x, y, pi-yaw, v) for x, y, yaw, v in blue+orange))
            kickoff = observations((0, 0, 0, 0), *blue, *orange)
            demolished = original.clone()
            demolished[:, :size, BASE_WIDTH+36] = 1.
            values = potential(torch.cat((original, rotated, mirror, kickoff, demolished)))
            self.assertEqual(values.shape, (5, 2))
            self.assertTrue(((values >= 0.) & (values <= .54)).all())
            torch.testing.assert_close(values[0], values[1].flip(-1))
            torch.testing.assert_close(values[0], values[2])
            self.assertFalse(values[3].any())
            self.assertEqual(values[4, 0], 0.)
