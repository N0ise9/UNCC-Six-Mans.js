from collections import Counter
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
from neural_play import Arena
from neural_retention import Schedule, SKILLS, report


WEIGHTS = dict(live={}, prior={}, timing={}, replays={})
LEVELS = dict(retention=True, gameplay=True, match_focus=True, match_review=True)


class RetentionTests(TestCase):
    def test_budget_tracks_elapsed_play_with_short_goals_and_missing_rematches(self):
        for available in (True, False):
            rng = Random(71)
            budget, totals = Schedule(), Counter()
            take = lambda rng: True if available else None
            for _ in range(4000):
                skill, retry = budget.choose(rng, take)
                limit = 75 if skill else 105 if retry else rng.randint(135, 240)
                ticks = rng.randint(1, limit) if rng.random() < .55 else limit
                budget.finish(ticks, skill, bool(retry))
                totals[skill or ("retry" if retry else "game")] += ticks
                totals["game"] += ticks  # paired full match field has equal seats
            total = sum(totals.values())
            for tag, target in dict(game=.80 if available else .85, retry=.05 if available else 0.,
                                    recovery=.075, aerial=.0375, wall=.0375).items():
                self.assertAlmostEqual(totals[tag] / total, target, delta=.002)
            self.assertLessEqual(budget.retries, 105)

    def test_no_cue_idle_credit_or_false_league_results_on_either_team(self):
        for size in (1, 2, 3):
            field = Arena(size, Random(72), "situations")
            sides = set()
            decisions = 0
            for skill in SKILLS:
                for _ in range(2):
                    with patch.object(field.budget, "choose", return_value=(skill, None)):
                        field.reset(WEIGHTS, [], [], LEVELS)
                    sides.add(field.team)
                    self.assertTrue(field.attempt.strict)
                    self.assertEqual(field.attempt.start, field.learners[field.focal].start)
                    self.assertEqual([s.slot for s in field.learners], list(range(field.team, 2*size, 2)))
                    self.assertTrue(all(not s.history.objective for s in field.learners))
                    self.assertFalse(field.skill or field.exercise or field.trial or field.opposition)
                    self.assertIsNone(field.sparring.rival)
                    for tick in range(75):
                        active = not field.attempt.closed
                        rewards, done, teachers = field.act_team([Controls()] * size)
                        decisions += size
                        if active:
                            self.assertEqual(teachers[field.focal], [-1] * 8)
                        self.assertTrue(np.isfinite(rewards).all())
                        if done:
                            break
                    self.assertTrue(done)
                    self.assertFalse(field.attempt.success)
            self.assertEqual(sides, {0, 1})
            totals = report(field.stats)
            self.assertEqual(totals["mechanics"], decisions)
            self.assertEqual(totals["gameplay"] + totals["retries"], 0)
            self.assertTrue(all(x["attempts"] == 2 and x["successes"] == 0 for x in totals["skills"]))

    def test_personal_bonus_paid_once_then_play_continues(self):
        field = Arena(3, Random(29), "situations")
        with patch.object(field.budget, "choose", return_value=("wall", None)):
            field.reset(WEIGHTS, [], [], LEVELS)
        trial = field.attempt
        def hit(sim, slot, cmd):
            self.assertEqual(slot, field.team + 2 * field.focal)
            self.assertIs(cmd, controls[field.focal])
            trial.closed = trial.success = True
        controls = [Controls() for _ in field.learners]
        with patch.object(trial, "observe", side_effect=hit) as check:
            for step in range(3):
                rewards = [0.] * 3
                field._retain(controls, rewards, step == 2)
                self.assertEqual(rewards[field.focal], .65 if not step else 0)
                self.assertEqual(sum(rewards), rewards[field.focal])
            check.assert_called_once()
        self.assertEqual(field.stats["retention_wall_successes"], 1)
        self.assertEqual(field.stats["retention_wall_decisions"], 9)

    def test_only_real_opponent_can_earn_a_retry_result(self):
        for fails in (False, True):
            field = Arena(2, Random(40), "situations")
            field.budget.retries = 105.
            field.sim.reset("defend")
            field.sparring._retries.append((field.sim, 19., 1))
            with patch("neural_competition.NextoTeam") as make:
                if fails:
                    make.side_effect = RuntimeError()
                make.return_value.return_value = [Controls()] * 2
                field.reset(WEIGHTS, [], [], dict(LEVELS, sparring="local"))
                self.assertEqual((field.clock, field.team, field.slot, field.length), (19., 1, 1, 105))
                field.length = 1
                _, done, _ = field.act_team([Controls()] * 2)
                self.assertTrue(done)
            totals = report(field.stats)
            self.assertEqual(totals["attempts"], int(not fails))
            self.assertEqual(totals["held"], int(not fails))
            self.assertEqual(totals["retries"], 0 if fails else 2)
            self.assertEqual(totals["gameplay"], 2 if fails else 0)
            self.assertIsNone(field.sparring.take_retry(field.rng))
