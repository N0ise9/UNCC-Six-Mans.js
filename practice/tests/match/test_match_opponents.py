"""Practice ladder checks with no live checkpoint, GPU or vendor model."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from arena import Controls
from match_opponents import DELAYS, NAMES, WINDOW, is_nexto, opponent, rivals, update


def sample(ladder, name, scores, mode=1, training=True):
    job = (Path(), (), name, mode, 0, "midfield", 1, 30, training)
    games = [dict(counts=dict(games=1, goalsFor=a, goalsAgainst=b)) for a, b in scores]
    return update(ladder, [job]*len(games), games)


class PracticeLadder(unittest.TestCase):
    def test_dispatch_and_evaluation_guard(self):
        from match_train import batch, practice_jobs
        from match_rollout import play
        report = dict(stage=4, generation=0, mode=1)
        jobs = practice_jobs(Path(), report, [("frozen",)], 12, True)
        self.assertEqual(jobs[0][2], NAMES[0])
        with patch("match_train.play") as parent, patch("concurrent.futures.ProcessPoolExecutor") as pool:
            batch(pool, jobs)
            parent.assert_called_once_with(*jobs[0])
            self.assertEqual(pool.submit.call_count, 11)
        with patch("match_rollout.Simulation"), self.assertRaisesRegex(ValueError, "full-strength"):
            play(*jobs[0][:-1], False)

    def test_parent_only_and_all_starts(self):
        self.assertFalse(is_nexto(("frozen",)))
        self.assertFalse(is_nexto("Nexto delay 0"))
        self.assertFalse(is_nexto("rush"))
        self.assertEqual(rivals(5, 4, 12, False, None), {})
        self.assertEqual(rivals(16, 4, 1, True, None), {})  # Long game
        for stage, interval in ((1, 4), (2, 3), (4, 1), (7, 1)):
            jobs = [rivals(g, stage, 12, True, None) for g in range(1, 361)]
            self.assertEqual(sum(bool(j) for j in jobs), 360//interval)
            self.assertEqual(sum(j.get(0) == "Nexto" for j in jobs), 144 if stage==7 else 72//interval)
            self.assertTrue(all(not j or (list(j) == [0] and is_nexto(j[0])) for j in jobs))
            for name in (NAMES[0], "Nexto"):
                starts = {g % 6 for g, j in enumerate(jobs, 1) if j.get(0) == name}
                self.assertEqual(starts, set(range(6)))

    def test_native_team_and_delay_reset(self):
        with patch("neural_sparring.NextoTeam") as build:
            sim = object()
            native = opponent("Nexto", Path(), sim, (1, 3))
            self.assertIs(native, build.return_value)
            build.assert_called_once_with(Path("sparring/nexto"), sim, (1, 3))
            with self.assertRaises(ValueError):
                opponent("rush", Path(), sim, (1, 3))
            team = opponent("Nexto delay 1", Path(), sim, (1, 3))
            a = SimpleNamespace(me=SimpleNamespace(demolished=False))
            b = SimpleNamespace(me=SimpleNamespace(demolished=False))
            steer = [Controls(steer=-1), Controls(steer=1)]
            boost = [Controls(boost=True), Controls(jump=True)]
            neutral = [Controls(), Controls()]
            native.side_effect = [steer, boost, steer, boost, steer, boost]
            self.assertEqual(team([a, b], True), neutral)
            self.assertEqual(team([a, b], False), steer)
            a.me.demolished = True
            self.assertEqual(team([a, b], False), [Controls(), boost[1]])
            a.me.demolished = False
            self.assertEqual(team([a, b], False), [Controls(), steer[1]])
            self.assertEqual(team([a, b], True), neutral)
            self.assertEqual(team([a, b], False), steer)
            self.assertEqual(native.call_count, 6)
            self.assertEqual([c.args[1] for c in native.call_args_list],
                             [True, False, False, False, True, False])

    def test_separate_modes_bounded_history_and_resume(self):
        old = sample(None, NAMES[0], [(1, 0)]*(WINDOW-1))
        restored = json.loads(json.dumps(old))
        other = sample(restored, NAMES[0], [(1, 0)], mode=2)
        self.assertEqual(other["tier"], 1)
        self.assertEqual(other["window"]["games"], 1)
        row = sample(other, NAMES[0], [(1, 0)])
        self.assertEqual(old, restored)
        self.assertEqual(row["tier"], 2)
        self.assertEqual(row["window"]["games"], 0)
        self.assertEqual(rivals(1, 7, 12, True, row, 1)[0], NAMES[1])
        self.assertEqual(rivals(1, 7, 12, True, row, 2)[0], NAMES[0])
        self.assertEqual(rivals(1, 7, 12, True, row, 3)[0], NAMES[0])
        row = sample(row, NAMES[1], [(0, 0)]*500)
        self.assertEqual(len(row["modes"]["1"]["scores"]), WINDOW)
        self.assertEqual(row["games"], 501+WINDOW)
        self.assertEqual(row["window"]["draws"], WINDOW)

    def test_exams_and_other_opponents_cannot_advance_tier(self):
        wins = [(1, 0)]*WINDOW
        row = sample(None, NAMES[0], [(0, 0)])
        self.assertEqual(sample(row, "Nexto", wins, training=False), row)
        self.assertEqual(sample(row, NAMES[0], wins, training=False), row)
        self.assertEqual(sample(row, "patient", wins), row)
        self.assertEqual(sample(row, ("frozen",), wins), row)
        full = sample(row, "Nexto", wins)
        self.assertEqual(full["fullGames"], WINDOW)
        self.assertEqual(full["tier"], 1)
        self.assertEqual(full["window"], row["window"])
        for scores in ([(1, 0)]*5 + [(0, 0)]*19, [(1, 0)]*12 + [(0, 1)]*12,
                       [(1, 0)]*16 + [(0, 3)]*8):
            row = sample(None, NAMES[0], scores)
            self.assertEqual(row["tier"], 1)

    def test_one_step_at_a_time_and_recovery(self):
        ladder = None
        for i, name in enumerate(NAMES):
            self.assertEqual(rivals(1, 4, 12, True, ladder), {0: name})
            ladder = sample(ladder, name, [(1, 0)]*WINDOW)
            self.assertEqual(ladder["tier"], min(i+2, len(DELAYS)))
        self.assertEqual(ladder["delayMs"], 0)
        self.assertEqual(ladder["fullGames"], WINDOW)
        ladder = sample(ladder, "Nexto", [(0, 1)]*WINDOW)
        self.assertEqual(ladder["tier"], len(DELAYS)-1)
        self.assertEqual(ladder["window"]["games"], 0)
