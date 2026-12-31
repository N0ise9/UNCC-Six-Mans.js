"""Verify precision, secondary impact and the terminal flight of shooting drills."""
from dataclasses import replace
from unittest import TestCase

from academy_episode import episode
from academy_feedback import measures
from academy_suite import curriculum
from tests.neural.neural_ground_flight_test import shot
from neural_specials import _Special


class FinishingTests(TestCase):
    def test_instructors_can_aim_full_difficulty_finishes(self):
        for skill in ("power_shot", "flip_shot", "hook_shot", "chip_shoot"):
            with self.subTest(skill=skill):
                rows = [episode(skill, 1+i%3, 462003+i, 1.) for i in range(9)]
                result = measures(curriculum(skill), dict(level=7, practiceRadius=2.), rows)[0]
                self.assertGreaterEqual(result["passed"], 7, result)
                self.assertLess(result["miss"], 1.)

    def test_chip_must_redirect_a_separated_second_touch_into_the_net(self):
        def finish(after, velocity, fresh=True):
            before = replace(after, time=.53, touched=False, velocity=velocity)
            task = _Special("chip_shoot", 0)
            task.first = replace(before, time=.1, ball=(0., 0., 150.))
            task.follow = True
            return task._setup(before, after, fresh, 140.)[1]

        for team in (0, 1):
            end = shot(team, y=3200., vy=1950.)
            self.assertTrue(finish(end, (0., 0., 0.)))
            self.assertFalse(finish(end, end.velocity))
            self.assertFalse(finish(end, (0., 0., 0.), fresh=False))
            # This post deflection goes in, but it isn't a clean finish.
            self.assertFalse(finish(shot(team, x=810., y=4900., vy=2500.), (0., 0., 0.)))
            self.assertFalse(finish(shot(team, y=3200., vy=1950., vz=1500.), (0., 0., 0.)))
