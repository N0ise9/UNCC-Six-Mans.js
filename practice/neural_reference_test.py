"""Actual RocketSim pickups during opt-in assessment matches."""
from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

import RocketSim as rs

from arena import Controls
from simulation import Simulation, _pickup_order


class ReferencePickupTests(TestCase):
    def contest(self, sim, left, right, big, *, delay_left=False):
        sim.reset("kickoff")
        pad = next(p for p in sim._arena.get_boost_pads() if p.is_big == big)
        x, y, _ = pad.get_pos().as_tuple()
        for slot, offset in ((left, -550 if delay_left else -90), (right, 90)):
            sim._cars[slot].set_state(rs.CarState(pos=rs.Vec(x, y + offset, 17), boost=5))
        sim.step(*[Controls()] * len(sim._cars))
        amounts = [sim.frame(slot).me.boost for slot in (left, right)]
        self.assertEqual(sorted(amounts), [5, 100 if big else 17])
        self.assertGreater(pad.get_state().cooldown, 0)
        return left if amounts[0] > amounts[1] else right

    def test_every_contested_pair_has_the_same_winner_across_arenas(self):
        # Keep arenas alive together so they cannot just reuse the same bodies.
        for order in ((1, 0), (1, 2, 3, 0), (2, 3, 5, 4, 1, 0)):
            sims = [Simulation(679416, len(order) // 2, reference=True, stable_pickups=True)
                    for _ in range(4)]
            for sim in sims:
                self.assertTrue(sim.stable_pickups)
                for first, second in combinations(order, 2):
                    self.assertEqual(self.contest(sim, first, second, False), first)
                    self.assertEqual(self.contest(sim, second, first, True), first)
                # Priority cannot take a pickup away from an earlier arrival.
                self.assertEqual(self.contest(sim, order[0], order[-1], False, delay_left=True), order[-1])

    def test_starts_observations_and_controls_survive_selection(self):
        ordinary = Simulation(70, 3, reference=True)
        stable = Simulation(70, 3, reference=True, stable_pickups=True)
        self.assertFalse(ordinary.stable_pickups)
        for drill in ("kickoff", "attack", "kickoff", "midfield", "defend"):
            ordinary.reset(drill)
            stable.reset(drill)
            self.assertTrue(stable.stable_pickups)
            self.assertEqual(len(stable._arena.get_cars()), 6)
            for slot in range(6):
                self.assertEqual(stable.neural_frame(slot), ordinary.neural_frame(slot))
            actions = [Controls(throttle=i / 8, boost=i == 1) for i in range(6)]
            stable.step_neural(*actions)
            for slot, car in enumerate(stable._cars):
                self.assertEqual(car.get_controls().throttle, actions[slot].throttle)
                self.assertEqual(car.get_controls().boost, actions[slot].boost)
                self.assertEqual(stable.frame(slot).me.id, slot + 1)

    def test_priority_varies_by_seed_and_survives_replacing_bodies(self):
        for seed, winner in ((0, 5), (2, 3)):
            sim = Simulation(seed, 3, reference=True, stable_pickups=True)
            self.assertEqual(self.contest(sim, 3, 5, False), winner)
            sim.fresh_cars()
            self.assertTrue(sim.stable_pickups)
            self.assertEqual(self.contest(sim, 3, 5, False), winner)

    def test_an_insufficient_first_pool_can_grow_once(self):
        sizes = []

        def probe(arena, cars):
            sizes.append(len(cars))
            if len(sizes) == 1:
                return sorted(cars, key=lambda car: car.team)
            return _pickup_order(arena, cars)

        with patch("simulation._pickup_order", side_effect=probe):
            sim = Simulation(679416, 3, reference=True, stable_pickups=True)
        self.assertEqual(sizes, [18, 32, 6])
        self.assertTrue(sim.stable_pickups)
        self.assertEqual(self.contest(sim, 3, 5, False), 3)

    def test_unsupported_or_unverified_order_falls_back_to_clean_reference(self):
        def grouped(arena, cars):
            return sorted(cars, key=lambda car: car.team)

        baseline = Simulation(679416, 3, reference=True)
        baseline.reset("kickoff")
        # No order, no alternating lineup in either pool, or a changed order
        # after removal of unused cars. Each must abandon the calibration.
        for probe, calls in ((AttributeError, 1), (grouped, 2), (lambda arena, cars: cars, 2)):
            with patch("simulation._pickup_order", side_effect=probe) as check:
                sim = Simulation(679416, 3, reference=True, stable_pickups=True)
            self.assertEqual(check.call_count, calls)
            self.assertFalse(sim.stable_pickups)
            self.assertEqual(sim._arena.tick_count, 0)
            self.assertEqual(len(sim._arena.get_cars()), 6)
            self.assertEqual(sim._arena.get_mutator_config().demo_mode, rs.DemoMode.DISABLED)
            sim.reset("kickoff")
            self.assertEqual(sim.neural_frame(0), baseline.neural_frame(0))

    def test_reference_only_and_opt_in(self):
        with self.assertRaises(ValueError):
            Simulation(1, stable_pickups=True)
        with patch("simulation._pickup_order") as check:
            for reference in (True, False):
                sim = Simulation(1, 3, reference=reference)
                self.assertFalse(sim.stable_pickups)
                self.assertEqual(sim._arena.tick_count, 0)
            check.assert_not_called()
