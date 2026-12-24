"""A preview can propose a flick. Only an actual launch qualifies."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_episode import episode, episodes_batch
from academy_replay import Recording
from neural_ground import FLICKS


class AcademyFlickTests(TestCase):
    def test_compensate_for_drift_then_hold_the_carry_for_the_delayed_release(self):
        for skill in FLICKS:
            with self.subTest(skill=skill):
                case = (skill, 1, 26, .95)
                demo = episode(*case)
                self.assertTrue(demo["success"])
                self.assertLessEqual(demo["error"], 2.)
                actions = demo["actions"]
                self.assertTrue(0. < abs(actions[0, 1]-1.) < 1.)
                jumps = np.flatnonzero(actions[:, 5])
                if skill == "delayed_flick":
                    self.assertGreaterEqual(jumps[-1]-jumps[0], 6)
                # The learner must reproduce a legal sequence unaided. A
                # balanced carry without the dodge cannot count as a flick.
                with patch("academy_flick.demonstrate", side_effect=AssertionError):
                    path = iter(actions)
                    self.assertTrue(episode(*case, act=lambda _: next(path)[None])["success"])
                    actions[jumps[-1], 5] = 0.
                    path = iter(actions)
                    idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                    self.assertFalse(episode(*case, act=lambda _: next(path, idle)[None])["success"])
        opposite = episode("delayed_flick", 1, 24, .95)
        self.assertGreater(opposite["actions"][0, 1], 1.)
        self.assertLess(episode("delayed_flick", 1, 26, .95)["actions"][0, 1], 1.)

    def test_the_challenger_can_still_take_the_ball_if_the_carry_runs_late(self):
        case = ("flick_45", 1, 24, .95)
        demo = episode(*case)
        self.assertTrue(demo["success"])
        actions = demo["actions"]
        path = iter(actions[:np.flatnonzero(actions[:, 5])[0]])
        keep_driving = np.array([2., 1., 1., 1., 1., 0., 0., 0.])
        recording = Recording(1)
        row = episodes_batch([case], lambda *_: next(path, keep_driving)[None], recordings={0: recording})[0]
        self.assertFalse(row["success"])
        self.assertGreater(row["seconds"], demo["seconds"])
        self.assertTrue(recording.finished()[-1, 3+10+8])  # Rival's touch
