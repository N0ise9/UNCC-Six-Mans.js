from copy import deepcopy
import json
from unittest import TestCase

from league_stability import MAX_SCALE, MIN_SCALE, Stability


def panel(score=.7):
    # All five equally weighted groups score the given fraction.
    errors = dict.fromkeys(("steer", "throttle", "pitch", "yaw", "roll"), 2*(1-score))
    timing = {button: dict(presses=1000, predicted=1000, matched=round(1000*score))
              for button in ("jump", "boost", "handbrake")}
    horizons = [dict(ms=ms, count=3000, brier=1-score) for ms in (100, 250, 500, 1000, 3000)]
    return dict(**errors, buttons=score, changes=dict(games=9, axes=1000, mae=2*(1-score)),
                planning=dict(games=9, horizons=horizons, timing=timing))


def feed(controller, *scores):
    for score in scores:
        controller.observe((controller.trained or 0)+100, panel(score))


class StabilityTests(TestCase):
    def test_plateau_requires_four_stable_intervals_per_increase(self):
        c = Stability()
        feed(c, .700, .701, .699, .700)
        self.assertEqual(c.scale, 1.)
        self.assertEqual(c.report()["stable"], 3)
        feed(c, .7)
        self.assertEqual((c.scale, c.reason), (1.05, "plateau"))
        feed(c, .700, .701, .700)
        self.assertEqual(c.scale, 1.05)
        feed(c, *([.7]*100))
        self.assertEqual(c.scale, MAX_SCALE)
        self.assertLessEqual(len(c.state()["history"]), 5)
        feed(c, .697, .694)
        self.assertEqual((c.scale, c.reason), (.90, "regressing"))

    def test_improvement_eases_rate_and_regression_backoff_is_stronger(self):
        c = Stability()
        feed(c, .7, .71)
        self.assertEqual(c.reason, "warming")
        self.assertEqual(c.scale, 1.)
        feed(c, .72)
        self.assertEqual((c.scale, c.reason), (.95, "improving"))
        self.assertAlmostEqual(c.report()["smoothed"], .7104)
        feed(c, .73, .74, .75, .76, .77)
        self.assertEqual(c.scale, .80)
        c = Stability()
        feed(c, .7, .69, .68)
        self.assertEqual((c.scale, c.reason), (.90, "regressing"))
        feed(c, .67, .66, .65, .64, .63, .62, .61)
        self.assertEqual(c.scale, MIN_SCALE)
        feed(c, *([.61]*12))
        self.assertGreater(c.scale, MIN_SCALE)

    def test_one_change_is_not_a_trend_and_oscillation_is_not_a_plateau(self):
        c = Stability()
        feed(c, .7, .7, .71)
        self.assertEqual((c.scale, c.reason), (1., "steady"))
        feed(c, .69, .71)
        self.assertEqual(c.reason, "unstable")
        self.assertLess(c.scale, 1.)
        self.assertEqual(c.stable, 0)
        c = Stability()
        for i in range(10):
            game = panel()
            presses = game["planning"]["timing"]
            presses["jump"]["matched"] = 650 if i % 2 else 750
            presses["boost"]["matched"] = 750 if i % 2 else 650
            c.observe(i*100, game)
        self.assertAlmostEqual(c.report()["score"], .70)
        self.assertEqual(c.reason, "unstable")
        self.assertLess(c.scale, 1.)

    def test_missing_score_never_changes_the_panel_definition(self):
        c = Stability()
        feed(c, .7, .7, .7, .7)
        initial = c.state()
        for key in ("pitch", "yaw", "roll", "steer", "throttle", "buttons"):
            for bad in (None, float("nan"), float("inf"), -1, 3):
                sample = panel()
                sample[key] = bad
                with self.assertRaises(ValueError):
                    c.observe(500, sample)
        sample = panel()
        sample["planning"]["games"] = 8
        with self.assertRaises(ValueError):
            c.observe(500, sample)
        sample = panel()
        sample["planning"]["timing"]["boost"]["matched"] += 500
        with self.assertRaises(ValueError):
            c.observe(500, sample)
        sample = panel()
        sample["planning"]["horizons"].pop()
        with self.assertRaises(ValueError):
            c.observe(500, sample)
        self.assertEqual(c.state(), initial)
        c.observe(600, panel())
        self.assertEqual(c.stable, 0)
        self.assertEqual(c.reason, "warming")
        self.assertEqual(c.scale, 1.)

    def test_slow_drift_and_offsetting_small_swings_are_not_flat(self):
        c = Stability()
        feed(c, .70, .701, .702, .703, .704, .705)
        self.assertLessEqual(c.scale, 1.)
        c = Stability()
        for i in range(7):
            sample = panel()
            sample["steer"] += (i % 2)*.05
            sample["roll"] -= (i % 2)*.05
            c.observe(i*100, sample)
        self.assertAlmostEqual(c.report()["score"], .70)
        self.assertEqual((c.scale, c.reason), (1., "steady"))

    def test_no_extra_learning_at_the_ceiling_or_for_a_sustained_decline(self):
        c = Stability()
        feed(c, *([.99]*12))
        self.assertEqual(c.reason, "mastered")
        self.assertLess(c.scale, 1.)
        c = Stability()
        feed(c, .7, .7, .7, .7, .7)
        for i in (6, 7):
            sample = panel()
            sample["steer"] += .1
            sample["pitch"] -= .1
            c.observe(100*i, sample)
        self.assertEqual(c.reason, "regressing")
        self.assertLess(c.scale, 1.)

    def test_resume_identity_idempotence_and_validation(self):
        c = Stability()
        self.assertEqual(c.report(), Stability(c.state()).report())
        feed(c, .65, .67, .68, .69, .69, .69)
        saved = json.loads(json.dumps(c.state()))
        restored = Stability(saved)
        duplicate = deepcopy(saved)
        restored.observe(600, panel(.9))
        self.assertEqual(restored.state(), duplicate)
        with self.assertRaises(ValueError):
            restored.observe(500, panel())
        for value in [.69]*8+[.71, .69, .71, .7]:
            feed(c, value)
            feed(restored, value)
            self.assertEqual(c.state(), restored.state())
        self.assertEqual(saved, duplicate)
        self.assertNotIn("history", restored.report())
        for bad in (dict(scale=3.), dict(reason="oops"), dict(smoothed=float("nan")),
                    dict(history=[[0.]]), dict(version=0)):
            with self.assertRaises(ValueError):
                Stability({**saved, **bad})
