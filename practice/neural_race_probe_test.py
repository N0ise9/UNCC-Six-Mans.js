import unittest
from types import SimpleNamespace
from unittest.mock import patch

from arena import Controls
import neural_acceleration as accel
import neural_race_probe as probe
from simulation import Simulation


class Pilot:
    def __init__(self, mode):
        self.mode = mode

    def step(self, frame):
        if self.mode == "coast":
            return Controls(throttle=1.)
        high = frame.ball[2] > 200 and self.mode != "low"
        return probe._charge("air" if high else "ground", round(frame.time * 15))


class RaceProbeTests(unittest.TestCase):
    def test_refuel_uses_fixed_reachable_routes_and_counts_each_failure_once(self):
        starts = []

        class Coast:
            def __init__(self, weights):
                self.first = True

            def step(self, frame):
                if self.first:
                    starts.append((frame.me.team, frame.me.pos, frame.ball))
                    self.first = False
                return Controls()

        for _ in range(2):
            rows = probe.refuel(None, pairs=1, driver_factory=Coast)
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r["starts"] == 2 and not r["solved"] for r in rows))
        self.assertEqual(len(starts), 24)
        self.assertEqual(starts[:12], starts[12:])
        self.assertEqual([team for team, *_ in starts], [0, 1]*12)

    def test_every_default_race_is_winnable_but_requires_more_than_throttle(self):
        for mode in ("pilot", "coast", "low"):
            for row in probe.benchmark(mode, driver_factory=Pilot):
                n = row["pairs"]
                high = row["kind"] == "air"
                if row["race"] != "open":
                    self.assertEqual(row["leaderFirst"], n, row)
                    self.assertEqual(row["first"], 0, row)
                elif mode == "coast" or (mode == "low" and high):
                    self.assertEqual(row["rivalFirst"], n, row)
                    self.assertEqual(row["first"], 0, row)
                else:
                    self.assertEqual(row["boosted"], n, row)
                    self.assertEqual(row["first"], n, row)
                    self.assertEqual(row["useful"], n, row)
                    self.assertEqual(row["highFirst"], n if high else 0, row)

    def test_continuous_play_keeps_each_driver_through_the_lead_in(self):
        starts = []

        class Tracked:
            def __init__(self, weights):
                self.times = []
                starts.append(self.times)

            def step(self, frame):
                self.times.append(frame.time)
                return Controls()

        with patch.object(probe, "_opportunity", return_value="ground") as observe:
            rows = probe.rolling(None, pairs=1, sizes=(2,), driver_factory=Tracked)
        self.assertEqual(len(starts), 4)
        self.assertTrue(all(t[:31] == [k / 15 for k in range(31)] for t in starts))
        self.assertEqual(observe.call_args_list[0].args[0].time, 2.)
        self.assertGreater(rows[0]["races"], 0)
        self.assertEqual((rows[0]["boosted"], rows[0]["jumped"], rows[1]["races"]), (0, 0, 0))

    def test_acceleration_scores_late_takeoffs_and_keeps_the_drivers_clock(self):
        sim = Simulation(0, 1, reference=True)
        for kind, index in (("speed_flip", 6), ("wave_dash", 1), ("chain_dash", 1)):
            path, _, _ = accel._trial(sim, 1, index % 2, 8533151 + index, kind)
            self.assertGreater(next(f.time for f, action in path if action.jump), .55)

            actions = iter(path)

            def replay(frame):
                reference, command = next(actions)
                self.assertEqual(reference.time, frame.time)
                return command

            result = probe._acceleration_trial(sim, SimpleNamespace(step=replay), 1, kind, index)
            self.assertIsNone(next(actions, None))
            self.assertTrue(result["verifiedFirst"], kind)

    def test_pure_boost_can_win_without_earning_a_mechanic(self):
        rows = probe.acceleration(None, pairs=2, sizes=(1,), driver_factory=lambda w: SimpleNamespace(step=accel._drive))
        self.assertEqual([row["kind"] for row in rows], list(accel.KINDS))
        self.assertTrue(any(row["supersonic"] and row["first"] for row in rows))
        self.assertFalse(any(row["jumped"] or row["verified"] or row["verifiedFirst"] for row in rows))
