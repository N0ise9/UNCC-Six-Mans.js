from collections import Counter
from dataclasses import replace
from math import pi
from unittest import TestCase
from unittest.mock import Mock, patch

from arena import Car, Controls, Frame
from neural_intercept import Intercept
import neural_opportunity_probe as probe


class OpportunityTests(TestCase):
    def setUp(self):
        self.car = Car(2, 1, (0, 950, 17), (0, -980, 0), -pi/2, 5)
        self.frame = Frame(3., self.car, (), (0, -130, 200), (0, -220, 570))
        self.hit = Intercept(.82, (0, -310, 456), (0, -200, 50), self.car)
        self.hits = {self.car.id: self.hit}

    def test_estimate_includes_rising_and_low_fuel_but_respects_rotation(self):
        self.assertTrue(probe._open(self.frame, self.hits))
        self.assertFalse(probe._open(replace(self.frame, touched=True), self.hits))
        self.assertFalse(probe._open(replace(self.frame, kickoff=True), self.hits))
        self.assertFalse(probe._open(self.frame, {2: replace(self.hit, point=(0, -310, 155))}))
        self.assertFalse(probe._open(self.frame, {2: replace(self.hit, point=(0, 1350, 510))}))
        for team, grounded, eta in ((0, True, .6), (1, True, .9), (1, False, 1.04)):
            other = replace(self.car, id=3, team=team, grounded=grounded)
            hits = {**self.hits, 3: replace(self.hit, car=other, time=eta)}
            self.assertFalse(probe._open(self.frame, hits))

    def test_one_rising_window_end_at_orange_first_touch(self):
        counts = Counter()
        sim = Mock()
        sim.frame.return_value = self.frame
        action = Controls()
        watch = probe._Watch(lambda *_: [action], counts)
        with (patch.object(probe, "intercepts", return_value=self.hits),
              patch.object(probe, "_offered", return_value=True)):
            for _ in range(3):
                watch([self.frame], False)
                watch.observe(sim, 4, [False, False], False)
            action = Controls(jump=True)
            watch([self.frame], False)
            air = replace(self.frame, me=replace(self.car, grounded=False, vel=(0, -980, 340)))
            sim.frame.return_value = air
            watch.observe(sim, 4, [False, False], False)
            action = Controls()
            watch([air], False)
            car = replace(air.me, pos=(0, -320, 390))
            sim.frame.return_value = replace(air, me=car, velocity=(0, -1400, 200))
            watch.observe(sim, 4, [False, True], False)
        sim.frame.assert_called_with(1)
        self.assertEqual(counts["jumpLabels"], 4)
        for key in ("windows", "risingWindows", "lowBoostWindows", "launchWindows",
                    "offeredWindows", "jumpAgreements", "highFirst", "usefulHighFirst"):
            self.assertEqual(counts[key], 1, key)
        self.assertIsNone(watch.seat)

    def test_no_credit_for_ties_waiting_or_jump_held_on_floor(self):
        for hits, ticks, ended, key in (([True, False], 1, False, "rivalFirst"),
                                        ([True, True], 1, False, "simultaneous"),
                                        ([False, False], 30, False, "noTouch"),
                                        ([False, False], 1, True, "noTouch")):
            counts = Counter()
            sim = Mock()
            sim.frame.return_value = self.frame
            watch = probe._Watch(lambda *_: [Controls(jump=True)], counts)
            with (patch.object(probe, "intercepts", return_value=self.hits),
                  patch.object(probe, "_offered", return_value=False)):
                for _ in range(ticks):
                    watch([self.frame], False)
                    watch.observe(sim, 4, hits, ended)
            self.assertEqual(counts[key], 1)
            self.assertEqual(counts["stayedDown"], 1)
            self.assertEqual(counts["highFirst"], 0)
            self.assertEqual(counts["launchWindows"], 0)

    def test_paired_unmodified_policies_and_deterministic_metrics(self):
        def idle():
            return lambda frames, reset: [Controls()] * len(frames)

        row, = probe.benchmark(idle, idle, sizes=(2,), seconds=2)
        self.assertEqual(row["games"], 4)
        self.assertEqual(row["candidate"], row["opponent"])
        self.assertEqual(set(row["candidate"]), set(probe.METRICS))
        for bad in (dict(pairs=0), dict(sizes=(4,)), dict(seconds=301)):
            with self.assertRaises(ValueError):
                probe.benchmark(idle, idle, **bad)
