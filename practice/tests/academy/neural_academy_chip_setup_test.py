"""Chip and Shoot must need its second hit on either side of the field."""
from dataclasses import replace
from math import dist
from random import Random
from unittest import TestCase

from arena import Controls
from tests.neural.neural_ground_flight_test import shot
from neural_specials import _Special, demonstration, reset
from simulation import Simulation


class ChipSetupTests(TestCase):
    def test_setup_that_scores_directly_or_off_a_post_ends_the_attempt(self):
        for team in (0, 1):
            for direct, end in (
                (True, shot(team, vy=1750., vz=250.)),
                (False, shot(team, x=810., y=4900., vy=2500., vz=220.)),
            ):
                with self.subTest(team=team, direct=direct):
                    before = replace(end, time=end.time-1/15, touched=False)
                    task = _Special("chip_shoot", team)
                    self.assertEqual(task._setup(before, end, True, 140.), (0., False))
                    self.assertTrue(task.closed)
                    self.assertIsNone(task.first)
                    self.assertTrue(task.setup_flight.scored)
                    self.assertEqual(task.setup_flight.direct, direct)
                    self.assertIsNone(task.finish_flight)

    def test_second_strike_redirects_an_off_target_pop(self):
        sim = Simulation(48)
        for team in (0, 1):
            for seed, level in ((1, 0.), (2, .5), (3, 1.)):
                with self.subTest(team=team, seed=seed):
                    sim.fresh_cars()
                    rng = Random(seed)
                    task = reset(sim, 1, team, "chip_shoot", rng, level)
                    before = sim.neural_frame(team)
                    contacts = []
                    for drive in demonstration("chip_shoot", before, rng):
                        actions = [Controls(), Controls()]
                        actions[team] = drive(before)
                        done = sim.step_neural(*actions)
                        after = sim.neural_frame(team)
                        _, won = task.step(sim, before, after, actions[team], done)
                        if after.touched:
                            contacts.append((before, after))
                        if task.closed:
                            break
                        before = after
                    self.assertTrue(won)
                    self.assertEqual(len(contacts), 2)
                    self.assertFalse(task.setup_flight.scored)
                    self.assertTrue(task.finish_flight.direct)
                    self.assertGreaterEqual(dist(before.velocity, after.velocity), 350.)
                    self.assertGreaterEqual(dist(before.velocity[:2], after.velocity[:2]), 220.)
