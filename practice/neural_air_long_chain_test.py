"""A triple or quadruple touch must finish through the opening in actual physics."""
from random import Random
from unittest import TestCase

from arena import Controls
from neural_air import demonstration, reset
from neural_trials import ground_flight
from simulation import Simulation


class LongChainTests(TestCase):
    def test_primary_instructors_score_the_rebound_on_both_teams(self):
        sim = Simulation(42)
        for skill, count in (("triple_touch", 3), ("quad_touch", 4)):
            for seed, level in ((0, 0.), (7, .35)):
                for slot in (0, 1):
                    with self.subTest(skill=skill, seed=seed, slot=slot):
                        sim.fresh_cars()
                        rng = Random(seed)
                        drill = reset(sim, 1, slot, skill, rng, level)
                        before = sim.neural_frame(slot)
                        commands = [Controls(), Controls()]
                        for action in demonstration(skill, before, rng):
                            commands[slot] = action
                            done = sim.step_neural(*commands)
                            after = sim.neural_frame(slot)
                            _, success = drill.step(sim, before, after, action, done)
                            if drill.closed:
                                break
                            before = after
                        self.assertTrue(success and drill.rebound and after.touched)
                        self.assertEqual(drill.count, count-1)
                        flight = ground_flight(after, record=True)
                        self.assertTrue(flight.scored and flight.direct, flight.reason)
                        self.assertLess(flight.crossing[2], 550.)
                        self.assertGreater(after.me.direction*flight.path[-1][1], 5211.)
