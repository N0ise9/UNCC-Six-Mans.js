"""CPU checks for bounded, training-only skill scheduling."""
from collections import Counter
import json
import random
from unittest import TestCase

from league_skill_schedule import SkillSchedule, WINDOW


def batch(schedule, rates=None):
    allocations = Counter(schedule.kinds(17))
    results = {k: (4*n, round(4*n*(rates or {}).get(k, .5))) for k, n in allocations.items()}
    total, hits = results["defense"]
    return results, dict(controlled=hits, emergency=0, rebound=0, miss=total-hits)


class SkillScheduleTests(TestCase):
    def test_seeded_shuffling_preserves_budget_and_global_rng(self):
        s = SkillSchedule()
        rng = random.getstate()
        kinds = s.kinds(11)
        self.assertIsInstance(kinds, tuple)
        self.assertEqual(kinds, s.kinds(11))
        self.assertNotEqual(kinds, s.kinds(12))
        self.assertEqual(random.getstate(), rng)
        initial = dict(defense=5, recovery=2, boost=2, powerslide=4, aerial=2, attack=1)
        self.assertEqual(Counter(kinds), initial)
        self.assertEqual(s.report(), dict(
            version=1, batches=0, updates=0,
            defense=dict(controlled=0, emergency=0, rebound=0, miss=0),
            skills={k: dict(slots=n, trials=0, hits=0, rate=None, trend=None, stalled=False)
                    for k, n in initial.items()}))

    def test_misses_with_some_success_beat_impossible_skills_and_improving_skills(self):
        s = SkillSchedule()
        rates = dict(defense=.25, boost=0., powerslide=.25, aerial=.75, attack=1.)
        for i in range(2*WINDOW):
            if i == WINDOW:
                rates["powerslide"] = .5
            s.record(*batch(s, rates), steps=2)
            report = s.report()
            skills = report["skills"]
            counts = Counter(s.kinds(i))
            self.assertEqual(sum(counts.values()), 16)
            self.assertTrue(all(1 <= v["slots"] == counts[k] <= 5 for k, v in skills.items()))
            if i+1 < 2*WINDOW:
                self.assertTrue(all(v["trend"] is None and not v["stalled"] for v in skills.values()))
        self.assertEqual(skills["defense"]["rate"], .25)
        self.assertTrue(skills["defense"]["stalled"])
        self.assertFalse(skills["attack"]["stalled"])
        self.assertEqual(skills["powerslide"]["trend"], .25)
        self.assertFalse(skills["powerslide"]["stalled"])
        self.assertGreater(counts["defense"], counts["boost"])
        self.assertGreater(counts["defense"], counts["attack"])
        # Same recent success rate. Spend more starts where the gain has stalled.
        self.assertEqual(skills["powerslide"]["rate"], skills["recovery"]["rate"])
        self.assertGreater(counts["recovery"], counts["powerslide"])
        self.assertEqual(report["updates"], 4*WINDOW)

    def test_old_trials_leave_window_but_survive_totals_and_resume(self):
        s = SkillSchedule()
        results, defense = batch(s)
        defense.update(emergency=2, rebound=3, miss=5)
        s.record(results, defense, steps=0)
        self.assertEqual(s.report()["defense"], defense)
        self.assertEqual(s.report()["updates"], 0)
        for _ in range(2*WINDOW):
            s.record(*batch(s, dict(defense=1.)), steps=1)
        state = s.state()
        self.assertEqual(len(state["history"]), 2*WINDOW)
        restored = SkillSchedule(json.loads(json.dumps(state)))
        report = restored.report()
        skill = report["skills"]["defense"]
        self.assertEqual(skill["rate"], 1.)
        self.assertEqual(skill["trend"], 0.)
        self.assertEqual(skill["trials"]-skill["hits"], 10)
        self.assertEqual(skill["hits"], report["defense"]["controlled"])
        self.assertEqual(sum(r["trials"] for r in report["skills"].values()), report["batches"]*64)
        self.assertEqual(restored.kinds(127), s.kinds(127))
        report["defense"]["controlled"] = state["defense"]["miss"] = 999
        state["history"][0].clear()
        self.assertEqual(s.report(), restored.report())
        for q in (s, restored):
            q.record(*batch(q), steps=2)
        self.assertEqual(s.state(), restored.state())

    def test_invalid_records_and_checkpoints_never_change_history(self):
        s = SkillSchedule()
        s.record(*batch(s), steps=1)
        state = s.state()
        results, defense = batch(s)
        for bad, outcome, steps in (
                (dict(results, boost=(8, 9)), defense, 1),
                (dict(results, attack=(8, 4), recovery=(4, 2)), defense, 1),
                (dict(results, extra=(4, 0)), defense, 1),
                (results, dict(defense, controlled=0, emergency=10), 1),
                (results, dict(defense, rebound=-1, emergency=1), 1),
                (results, defense, -1), (results, defense, True)):
            with self.assertRaises(ValueError):
                s.record(bad, outcome, steps)
            self.assertEqual(s.state(), state)
        for bad in (dict(version=2), dict(batches=0), dict(updates=-1), dict(history=[]),
                    dict(defense={}), dict(totals=dict(results, boost=(8, 0)))):
            with self.assertRaises(ValueError):
                SkillSchedule(dict(state, **bad))
