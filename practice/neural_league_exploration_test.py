"""Synthetic training waves. No simulation, network or exam is required."""
import json
from unittest import TestCase

import league_exploration as schedule


def initial(step=300):
    report = dict(updates=step, championUpdate=0)
    schedule.initialize(report)
    return report


def wave(report, mode, *, ready=True, profile_ready=None, accepted=True, completed=True, outcome="even",
         measures=True, goals=2, rival_games=True):
    report["updates"] += int(accepted)
    game = int(completed)
    champ = dict(games=game, wins=game*int(outcome == "win"), draws=game*int(outcome == "even"),
                 touchesFor=20, touchesAgainst=20, goalsFor=1, goalsAgainst=1)
    nexto = dict(games=game*int(rival_games), wins=0, draws=0, touchesFor=5, touchesAgainst=45,
                 goalsFor=0, goalsAgainst=goals)
    result = dict(mode=mode, updates=int(accepted), championReady=ready,
                  opponents=dict(champion=champ, nexto=nexto, self={}, history={}))
    if profile_ready is not None:
        result["profileReady"] = profile_ready
    if measures:
        result["measures"] = {k: dict(ticks=3000) for k in ("champion", "nexto")}
    schedule.observe(report, result)


def sample(report, count=1, **kwargs):
    for _ in range(schedule.WAVES*count):
        for mode in range(1, 4):
            wave(report, mode, **kwargs)


class ExplorationTest(TestCase):
    def test_use_whole_wave_champion_check_during_history_swaps(self):
        report = initial()
        row = report["explorationState"]["collecting"]["1"]
        wave(report, 1, ready=True, profile_ready=False)
        self.assertEqual(row["waves"], 0)
        wave(report, 1, ready=False, profile_ready=True)
        self.assertEqual(row["waves"], 1)
        self.assertEqual(row["champion"]["games"], 1)

    def test_rate_moves_once_on_confirmed_trends_and_ignores_one_good_window(self):
        report = initial()
        self.assertEqual(report["learningRate"], 1.e-5)
        sample(report, 2)
        self.assertEqual(report["learningRate"], 1.e-5)
        sample(report)
        self.assertEqual(report["learningRate"], 1.25e-5)
        self.assertEqual(report["exploration"], .21)
        for _ in range(schedule.COOLDOWN):
            for mode in (1, 2, 3):
                wave(report, mode)
        sample(report)
        sample(report, outcome="win")
        restored = json.loads(json.dumps(report))
        schedule.initialize(restored)
        self.assertEqual(restored, report)
        sample(restored, outcome="win")
        self.assertEqual(restored["learningRate"], 1.e-5)
        self.assertEqual(restored["exploration"], .18)
        sample(report, outcome="loss")
        self.assertEqual(report["learningRate"], 1.25e-5)
        self.assertEqual(report["exploration"], .21)

    def test_legacy_state_keeps_noise_and_starts_fresh_comparison_once(self):
        report = initial()
        sample(report, 3)
        state = report["explorationState"]
        state.pop("rate")
        state["collecting"]["1"]["waves"] = 42
        schedule.initialize(report)
        self.assertEqual(state["collecting"]["1"]["waves"], 0)
        self.assertEqual(report["learningRate"], 1.e-5)
        self.assertEqual(report["exploration"], .21)
        state["rate"] = -1
        with self.assertRaises(ValueError):
            schedule.initialize(report)

    def test_steering_and_champion_penalty_end_together_even_on_an_old_learner(self):
        report = initial(5000)
        report["steeringSince"] = 5000-127
        wave(report, 2, accepted=False)
        self.assertGreater(report["anchorWeight"], 0.)
        wave(report, 3)
        self.assertEqual(report["anchorWeight"], 0.)
        schedule.initialize(report, reset=True)
        self.assertEqual(report["anchorWeight"], 0.)

    def test_warmup_and_old_checkpoint_never_use_prior_results(self):
        report = initial(0)
        self.assertEqual(report["exploration"], .4)
        for step, scale in ((128, .29), (256, .18)):
            report["updates"] = step-1
            wave(report, 1)
            self.assertAlmostEqual(report["exploration"], scale)
        self.assertEqual(report["explorationState"]["collecting"]["1"]["waves"], 0)
        old = dict(updates=5000, championUpdate=901, examHistory=[dict(promote=False)]*10)
        schedule.initialize(old)
        self.assertEqual(old["exploration"], .18)
        self.assertEqual(old["anchorWeight"], .01)
        sample(old, 2, measures=False)
        self.assertEqual(old["exploration"], .18)
        sample(old, measures=False)
        self.assertEqual(old["exploration"], .21)
        self.assertLess(old["anchorWeight"], .01)

    def test_all_three_modes_require_both_opponents_and_actual_updates(self):
        report = initial()
        for _ in range(3*schedule.WAVES):
            wave(report, 1)
            wave(report, 2, accepted=False)
            wave(report, 3, rival_games=False)
        state = report["explorationState"]
        self.assertEqual(state["windows"], [])
        for _ in range(schedule.WAVES):
            wave(report, 2)
        self.assertEqual(state["windows"], [])
        for _ in range(schedule.GAMES):
            wave(report, 3)
        self.assertEqual(len(state["windows"]), 1)

    def test_lower_rate_during_improvement_and_hold_for_noisy_reversals(self):
        for second, third in (("win", "win"), ("win", "loss"), ("even", "win")):
            report = initial()
            sample(report)
            sample(report, outcome=second)
            sample(report, outcome=third)
            self.assertEqual(report["exploration"], .18)
            self.assertEqual(report["learningRate"], 7.5e-6 if second == third else 1.e-5)
        report = initial()
        sample(report)
        sample(report, 2, goals=1)
        self.assertEqual(report["exploration"], .18)
        self.assertIn("improving", report["explorationReason"])

    def test_persistent_decline_reverses_a_change_after_cooldown(self):
        report = initial()
        sample(report, 3)
        self.assertEqual(report["exploration"], .21)
        for _ in range(schedule.COOLDOWN):
            for mode in (1, 2, 3):
                wave(report, mode, outcome="loss")
        self.assertEqual(report["explorationState"]["collecting"]["2"]["waves"], 0)
        sample(report)
        sample(report, outcome="loss")
        self.assertEqual(report["exploration"], .21)
        sample(report, outcome="loss")
        self.assertEqual(report["exploration"], .18)
        self.assertEqual(report["anchorWeight"], .01)
        self.assertEqual(report["learningRate"], 1.e-5)

    def test_promotion_restarts_evidence_and_skips_transition_wave(self):
        report = initial()
        sample(report, 2)
        report["championUpdate"] = 500
        schedule.initialize(report, reset=True)
        state = report["explorationState"]
        self.assertFalse(state["windows"])
        wave(report, 1, ready=False)
        wave(report, 1, ready=True)
        self.assertEqual(state["collecting"]["1"]["waves"], 0)
        wave(report, 1)
        self.assertEqual(state["collecting"]["1"]["waves"], 1)
        report["championUpdate"] = 501
        wave(report, 1)
        self.assertEqual(report["explorationState"]["collecting"]["1"]["waves"], 0)

    def test_save_resume_and_extreme_plateau_stay_bounded(self):
        report = initial()
        sample(report, 2)
        wave(report, 1, ready=False)
        wave(report, 2, measures=False)
        saved = json.loads(json.dumps(report, allow_nan=False))
        schedule.initialize(saved)
        self.assertEqual(saved, report)
        for r in (report, saved):
            sample(r, 32)
            self.assertEqual(r["exploration"], .36)
            self.assertEqual(r["learningRate"], 1.5e-5)
            self.assertEqual(r["anchorWeight"], .002)
            self.assertLessEqual(len(r["explorationState"]["windows"]), 2)
        self.assertEqual(saved, report)
