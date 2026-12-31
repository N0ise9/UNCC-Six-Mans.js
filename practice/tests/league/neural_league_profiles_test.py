"""CPU-only tests of per-mode practice summaries and checkpoint boundaries."""
import json
from unittest import TestCase

from league_profiles import Profiles, WINDOW


def sample(**changes):
    row = dict(ticks=2048, touches=93, opposingTouches=86, goalsFor=4, goalsAgainst=2,
               threats=11, interventions=1, shots=12, conversions=2,
               challenges=13, challengeWins=3, kickoffs=14, kickoffWins=4,
               aerials=15, aerialHits=5, recoveries=16, quickRecoveries=6,
               boostTicks=3100, usefulBoostTicks=2010)
    row.update(changes)
    return row


class ProfilesTest(TestCase):
    def test_modes_and_learner_team_counters_are_distinct(self):
        p = Profiles()
        p.observe(3, 20534, sample())
        p.observe(1, 20535, sample(shots=0, conversions=0))
        report = p.report()
        self.assertEqual(set(report), {"1", "2", "3"})
        self.assertIsNone(report["2"]["firstUpdate"])
        self.assertIsNone(report["2"]["lastUpdate"])
        self.assertEqual(report["1"]["skills"]["finishing"]["attempts"], 0)
        self.assertEqual((report["3"]["firstUpdate"], report["3"]["lastUpdate"]), (20534, 20534))
        self.assertEqual({k: (v["hits"], v["attempts"]) for k, v in report["3"]["skills"].items()},
                         dict(defense=(1, 11), finishing=(2, 12), challenge=(3, 13),
                              kickoff=(4, 14), aerial=(5, 15), recovery=(6, 16), boost=(2010, 3100)))

    def test_repeated_update_counts_played_waves_and_pools_opportunities(self):
        p = Profiles()
        p.observe(2, 0, sample(shots=1, conversions=1))
        p.observe(2, 0, sample(shots=9, conversions=0))
        p.observe(2, 1, dict.fromkeys(sample(), 0))
        row = p.report()["2"]
        self.assertEqual((row["waves"], row["firstUpdate"], row["lastUpdate"]), (2, 0, 0))
        self.assertEqual(row["skills"]["finishing"], dict(hits=1, attempts=10,
                                                           previousHits=0, previousAttempts=0))

    def test_compare_only_full_adjacent_windows_and_evict_one_wave_at_a_time(self):
        p = Profiles()
        for i in range(2*WINDOW-1):
            p.observe(3, 3*i, sample(interventions=int(i < WINDOW)))
        self.assertEqual(p.report()["3"]["previousWaves"], 0)
        self.assertEqual(p.report()["3"]["skills"]["defense"]["previousAttempts"], 0)
        p = Profiles(json.loads(json.dumps(p.state())))
        p.observe(3, 3*(2*WINDOW-1), sample(interventions=0))
        row = p.report()["3"]
        self.assertEqual((row["waves"], row["previousWaves"]), (WINDOW, WINDOW))
        self.assertEqual((row["firstUpdate"], row["lastUpdate"]), (3*WINDOW, 3*(2*WINDOW-1)))
        self.assertEqual((row["previousFirstUpdate"], row["previousLastUpdate"]), (0, 3*(WINDOW-1)))
        self.assertEqual(row["skills"]["defense"], dict(hits=0, attempts=11*WINDOW,
                                                         previousHits=WINDOW, previousAttempts=11*WINDOW))
        p.observe(3, 6*WINDOW, sample(interventions=2))
        self.assertEqual(len(p.state()["rows"]["3"]), 2*WINDOW)
        self.assertEqual(p.report()["3"]["skills"]["defense"], dict(
            hits=2, attempts=11*WINDOW, previousHits=WINDOW-1, previousAttempts=11*WINDOW))

    def test_state_is_independent_and_invalid_history_is_rejected(self):
        p = Profiles()
        p.observe(1, 10, sample())
        saved = p.state()
        restored = Profiles(saved)
        saved["rows"]["1"][0][0] = 5
        self.assertEqual(p.report()["1"]["firstUpdate"], 10)
        self.assertEqual(restored.state(), p.state())
        row = saved["rows"]["1"][0]
        for bad in ([row]*(2*WINDOW+1), [row[:-1]], [[-1, *row[1:]]],
                    [[10, True, *row[2:]]], [[10, 12, 11, *row[3:]]],
                    [[10, *row[1:]], row]):
            saved["rows"]["1"] = bad
            with self.assertRaises(ValueError):
                Profiles(saved)
        for bad in ({}, dict(p.state(), version=2), dict(p.state(), rows={"2": []})):
            with self.assertRaises(ValueError):
                Profiles(bad)
        with self.assertRaises(ValueError):
            p.observe(1, 11, sample(aerialHits=16))
        self.assertEqual(restored.state(), p.state())
