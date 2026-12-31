"""Goal-line deadlines, keeper handoffs and physical saves on both goals."""
from collections import Counter
from dataclasses import replace
from math import pi
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from arena import Car, Controls, Frame
from match_choices import choices
from match_guard import Dive, incoming, intercept
from match_live import SHAPES
from match_policy import INDEX, goal_lane
from match_rollout import MatchTeam, Seat
from match_rotation import Rotation
from match_save_probe import Shot, _unopposed, play
from simulation import _init_field, rs
from tests.match.test_match_kickoff import motor
from tests.match.test_match_save_probe import Idle


def frame(side):
    d = 1-2*side
    car = Car(1, side, (-600*d, -4400*d, 17), (0, 0, 0), d*pi/2, 33)
    return Frame(1., car, (), (-500*d, -2000*d, 93), (0, -1800*d, 0), flip_available=True)


def weights():
    return tuple(np.zeros(shape, np.float32) for shape in SHAPES)


class GuardTests(unittest.TestCase):
    def test_slow_roll_at_goal_line_uses_exact_scoring_deadline(self):
        line = rs.RLConst.SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + rs.RLConst.BALL_COLLISION_RADIUS_SOCCAR
        for side in (0, 1):
            d = 1-2*side
            f = replace(frame(side), ball=(0, -5190*d, 94), velocity=(0, -150*d, 0))
            with self.subTest(side=side):
                self.assertFalse(goal_lane(f, 1-side))
                path = incoming(f)
                self.assertTrue(path)
                deadline, point, _ = path[-1]
                self.assertAlmostEqual(-point[1]*d, line)
                tick, _ = _unopposed(side, f.ball, f.velocity)
                self.assertAlmostEqual(deadline*120, tick, delta=1.)
                _, _, hit = intercept(f.me, path)
                self.assertLessEqual(hit.time, deadline)
                self.assertLessEqual(-hit.point[1]*d, line)

    def test_misses_receding_balls_and_kickoff_are_not_emergencies(self):
        for side in (0, 1):
            d = 1-2*side
            f = frame(side)
            with self.subTest(side=side):
                self.assertTrue(incoming(f))
                self.assertFalse(incoming(replace(f, ball=(1330*d, -2850*d, 93))))
                self.assertFalse(incoming(replace(f, velocity=(0, 1800*d, 0))))
                self.assertFalse(incoming(replace(f, kickoff=True)))

    def test_keeper_is_the_car_that_can_block_even_if_teammate_is_closer(self):
        for side in (0, 1):
            d = 1-2*side
            f = frame(side)
            mate = replace(f.me, id=3, pos=(300*d, -1650*d, 17), vel=(0, 1600*d, 0))
            f = replace(f, others=(mate,))
            with self.subTest(side=side):
                roles, _ = Rotation().observe(f, False, Counter())
                self.assertEqual((roles[1].rank, roles[3].rank), (0, 1))
                for view in (f, replace(f, me=mate, others=(f.me,))):
                    role = roles[view.me.id]
                    self.assertTrue(role.danger)
                    self.assertEqual(role.leader, f.me.id)
                    obs, _, _ = choices(view, assignment=role)
                    allowed = {key for key, i in INDEX.items() if obs.bias[i] > -1000.}
                    if role.rank == 0:
                        self.assertEqual(allowed, {"save"})
                    else:
                        self.assertTrue(allowed)
                        self.assertFalse(allowed & {"save", "low_boost_save"})

    def test_threat_interrupts_a_held_pad_run_and_jump_on_the_same_decision(self):
        policy = weights()
        policy[5][INDEX["small_pads"]] = 200.
        for side in (0, 1):
            d = 1-2*side
            f = frame(side)
            for fuel, expected in ((8., "low_boost_save"), (33., "save")):
                with self.subTest(side=side, fuel=fuel):
                    with patch("match_skills.Skills", return_value=motor()):
                        seat = Seat(Path(), policy, None)
                    counts, skills = Counter(), Counter()
                    # Neither the pad nor the car changes. The speed delta alone
                    # is below the ordinary 1250-unit replanning threshold.
                    first = replace(f, me=replace(f.me, boost=fuel), velocity=(0, -625*d, 0),
                                    pads=((-600*d, -3400*d, False, 0.),))
                    seat.drive(first, counts, skills)
                    self.assertEqual(seat.key, "small_pads")
                    self.assertGreater(seat.left, 0)
                    self.assertFalse(seat.emergency)
                    seat.motor.leap = (first.time, False)
                    second = replace(first, time=first.time+1/15, velocity=f.velocity)
                    seat.drive(second, counts, skills)
                    self.assertEqual(seat.key, expected)
                    self.assertTrue(seat.emergency)
                    self.assertIsNone(seat.motor.leap)
                    self.assertIsNotNone(seat.motor.sequence)

    def check_save(self, side, ball, velocity, defender, high=False):
        _init_field()
        goal = _unopposed(side, ball, velocity)
        self.assertIsNotNone(goal)
        self.assertEqual(goal[1] > 300, high)
        shot = Shot(122, 1, side, ball, velocity, (defender,), *goal)
        self.assertTrue(play(shot, Idle()).conceded)
        with patch("match_skills.Skills", return_value=motor()):
            result = play(shot, MatchTeam(Path(), weights()))
        self.assertTrue(result.touched)
        self.assertTrue(result.saved)
        self.assertFalse(result.conceded)
        self.assertGreaterEqual(result.ticks, shot.goal_tick+360)

    def test_a_dropped_release_packet_does_not_hold_jump_through_a_dodge(self):
        f = frame(0)
        dodge = Controls(jump=True, yaw=-1.)
        steps = ((3, Controls(jump=True)), (3, Controls()), (10, dodge))
        dive = Dive(f.time, incoming(f), steps, 16)
        self.assertTrue(dive.command(f).jump)
        self.assertFalse(dive.command(replace(f, time=f.time+7/120.)).jump)
        self.assertEqual(dive.command(replace(f, time=f.time+8/120.)), dodge)
        self.assertFalse(dive.active(replace(f, velocity=(0, -1800, 720))))

    def test_real_low_and_high_saves_survive_the_follow_through(self):
        for side in (0, 1):
            d = 1-2*side
            f = frame(side)
            for high in (False, True):
                with self.subTest(side=side, high=high):
                    ball = (*f.ball[:2], 270.) if high else f.ball
                    velocity = (*f.velocity[:2], 690.) if high else f.velocity
                    x = -700 if high else -960
                    defender = (x*d, f.me.pos[1], f.me.yaw, 0., f.me.boost, 0.)
                    self.check_save(side, ball, velocity, defender, high)

    def test_last_second_lateral_dodge_is_reachable_after_drive_trials(self):
        # A turning keeper has 54 ticks to stop this shot. The steering
        # alternatives miss. The later of the two lateral dodges reaches it.
        for side in (0, 1):
            d = 1-2*side
            with self.subTest(side=side):
                defender = (-756*d, -4900*d, .63+pi*side, 375., 33., 0.)
                self.check_save(side, (-500*d, -4420*d, 93), (0, -1850*d, 0), defender)


if __name__ == "__main__":
    unittest.main()
