"""Check measured launch credit separately from the catch and turn."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_ball import travel
from academy_episode import episode, episodes_batch
from academy_execution import Execution, _possession
from academy_feedback import measures
from academy_mechanics import _simulate
from academy_suite import curriculum
from arena import Car, Controls, Frame
from neural_ground import FLICKS, _Ground


IDLE = np.array([1., 1., 1., 1., 1., 0., 0., 0.])


def replay(case, actions):
    path = iter(actions)
    return episodes_batch([case], lambda *_: next(path, IDLE)[None], diagnose=True)[0]


class FlickScoringTests(TestCase):
    def test_setup_and_neutral_jump_supply_no_precision_points(self):
        for key in FLICKS:
            case = (key, 1, 26, .95)
            demo = episode(*case)
            self.assertTrue(demo["success"])
            self.assertNotIn("precisionObserved", demo)
            dodge = np.flatnonzero(demo["actions"][:, 5])[-1]
            for jump in (0., 1.):
                with self.subTest(skill=key, jump=jump):
                    path = demo["actions"].copy()
                    path[dodge, 2:5] = 1.
                    path[dodge, 5] = jump
                    row = replay(case, path)
                    self.assertFalse(row["success"])
                    self.assertIs(row["precisionObserved"], False)
                    self.assertGreater(row["progress"], 0.)
                    skill = curriculum(key)
                    for level in (1, 7):
                        stage = dict(level=level, practiceRadius=skill.levels[level-1].radius)
                        result, reward = measures(skill, stage, [row])
                        self.assertEqual(result["passed"], 0)
                        self.assertEqual(reward.components["precision"][0], 0.)
                        self.assertGreater(reward.components["efficiency"][0], 0.)

    def test_a_native_turn_can_earn_partial_credit_even_if_the_ball_is_missed(self):
        for key in ("flick_45", "flick_90"):
            case = (key, 1, 26, .95)
            path = episode(*case)["actions"]
            dodge = np.flatnonzero(path[:, 5])[-1]
            path[dodge, 2:4] = 2.-path[dodge, 2:4]
            row = replay(case, path)
            self.assertFalse(row["success"])
            _, reward = measures(curriculum(key), dict(level=7, practiceRadius=2.), [row])
            self.assertGreater(reward.components["precision"][0], 0.)
            self.assertEqual(reward.components["completion"][0], 0.)

    def test_delayed_release_at_exactly_six_ticks_and_not_five(self):
        # Native takeoff at 12/15 s and dodge at 18/15 s. Binary floating
        # point subtraction yields 0.3999999999999999 rather than 0.4.
        case = list(starts("delayed_flick", 7, 20261226843, 9))[1][1]
        actions = np.tile(IDLE, (18, 1))
        actions[:2, 1] = 1.1943109035491943
        actions[0, 0] = 1.25
        actions[7:11, 0] = 2.
        actions[11:14, 5:7] = 1.
        actions[13, 0] = 2.
        actions[-1, 2] = 0.
        actions[-1, 5] = 1.
        on_time = replay(case, actions)
        self.assertTrue(on_time["success"])
        self.assertTrue(all(state == 2 for state, _ in on_time["checks"].values()))
        early = replay(case, np.delete(actions, -2, axis=0))
        self.assertFalse(early["success"])
        self.assertEqual(early["checks"]["Wait ≥ 0.4 s before dodging"][0], 1)

    def test_contested_carry_reports_interruption_in_worker_rows(self):
        case = ("flick_45", 1, 24, .95)
        actions = episode(*case)["actions"]
        path = iter(actions[:np.flatnonzero(actions[:, 5])[0]])
        drive = np.array([2., 1., 1., 1., 1., 0., 0., 0.])
        with patch("academy_mechanics.Decisions", return_value=lambda *_: next(path, drive)[None]):
            row = _simulate(None, [(0, case)], False, diagnose=True)[0]
        self.assertNotIn("states", row)
        self.assertIs(row["precisionObserved"], False)
        self.assertFalse(row["success"])
        status, reason = row["checks"]["Keep the ball uncontested through the flick"]
        self.assertEqual(status, 1)
        self.assertIn("opponent", reason)
        _, rewards = measures(curriculum("flick_45"), dict(level=1, practiceRadius=18.), [row])
        self.assertEqual(rewards.components["precision"][0], 0.)

    def test_speed_and_change_must_all_be_met_on_one_launch_touch(self):
        car = Car(1, 0, (0., 0., 200.), (0., 900., 0.), 1.57, 60., grounded=False)
        native = SimpleNamespace(has_flipped=True)
        sim = SimpleNamespace(_cars=[SimpleNamespace(get_state=lambda: native)])
        for up, forward, change, expected in ((240, 1250, 500, 0), (300, 1150, 500, 1),
                                             (300, 1250, 400, 2), (300, 1250, 401, None)):
            with self.subTest(up=up, forward=forward, change=change):
                before = Frame(17/15, car, (), (0., 0., 310.), (0., forward-change, up), flip_available=True)
                after = replace(before, time=18/15, touched=True, velocity=(0., forward, up), flip_available=False)
                task = _Ground(0, "flick", before, 1, .5)
                task.contact = task.loaded = True
                task.driving, task.released, task.release_heading = .2, .8, car.yaw
                _, success = task.step(sim, before, after, Controls(jump=True, pitch=-1.), True)
                self.assertEqual(success, expected is None)
                evidence = Execution("flick")
                _possession(evidence.check, "flick", task, before, after, False, success)
                scores = [state for state, _ in list(evidence.rows.values())[-3:]]
                self.assertEqual(scores, [1 if i == expected else 2 for i in range(3)])

    def test_failed_ball_travel_rejects_even_a_clean_dodge(self):
        for key in FLICKS:
            case = (key, 1, 26, .95)
            actions = episode(*case)["actions"]
            def short(frame, key, side, *, record):
                return travel(replace(frame, velocity=(0., 100., 0.)), key, side, record=record)
            with patch("academy_ball.travel", side_effect=short):
                row = replay(case, actions)
            self.assertFalse(row["success"])
            self.assertEqual(row["checks"]["Move the ball 575 uu upfield"][0], 1)
            _, reward = measures(curriculum(key), dict(level=7, practiceRadius=2.), [row])
            self.assertEqual(reward.total[0], 0.)
