"""The first lesson must not count a brush or an opponent hit as a catch."""
from dataclasses import replace
from unittest import TestCase

from arena import Car, Frame
from neural_first_lesson import Contact, KINDS, trial
from simulation import Simulation


class FirstLessonTests(TestCase):
    def frame(self, side):
        d = 1 - 2*side
        return Frame(0., Car(0, side, (0., -100*d, 17.), (0., 800*d, 0.), 0., 70.),
                     (), (0., 0., 93.), (0., 800*d, 0.), touched=True)

    def test_solo_touch_is_not_control(self):
        for side in (0, 1):
            with self.subTest(side=side):
                f = self.frame(side)
                tracker = Contact()
                self.assertFalse(tracker.step(f, 0, True, False, 0))
                far = replace(f, ball=(1100., 0., 93.), touched=False)
                for tick in range(1, 19):
                    finished = tracker.step(far, tick, False, False, 0)
                self.assertTrue(finished)
                self.assertEqual(tracker.result, "touch_only")

    def test_control_requires_follow_through_in_either_direction(self):
        for side in (0, 1):
            with self.subTest(side=side):
                d = 1-2*side
                f = self.frame(side)
                tracker = Contact()
                tracker.step(f, 0, True, False, 0)
                for tick in range(1, 13):
                    progress = 56*tick*d
                    controlled = replace(f, me=replace(f.me, pos=(0., progress-100*d, 17.)),
                                         ball=(0., progress, 93.), touched=False)
                    finished = tracker.step(controlled, tick, False, False, 0)
                self.assertTrue(finished)
                self.assertEqual(tracker.result, "control")

    def test_simultaneous_or_enemy_contact_invalidates_reward(self):
        for side in (0, 1):
            tracker = Contact()
            self.assertTrue(tracker.step(self.frame(side), 0, True, True, 0))
            self.assertEqual(tracker.result, "lost")
            self.assertIsNone(tracker.hit)

    def test_idle_controls_do_not_earn_catch_in_fixtures(self):
        sim = Simulation(117, 1, reference=True)
        for kind in KINDS:
            for side in (0, 1):
                self.assertNotEqual(trial(sim, 710002, side, kind)[0], "control")
