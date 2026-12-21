from collections import Counter
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from neural_features import INPUTS
from neural_model import NeuralTeam
from neural_match_lessons import MatchLessons
from neural_save_focus import direct_threat
from neural_save_lessons import SaveLessons, _Shot, _proposals, _trial
from simulation import Simulation


class Idle:
    def action_logits(self, x):
        scores = torch.zeros((len(x), 8, 3))
        scores[:, :5, 1] = 1.
        return scores


class SaveLessonTests(TestCase):
    def test_rehearse_lower_saves_only_when_idle_would_concede(self):
        lessons, counts, rng = MatchLessons(), Counter(), Random(37)
        case = lessons.saves
        path = np.ones((10, INPUTS), np.float32), np.ones((10, 8), np.int64)
        sim = Simulation(12, 1, reference=True)
        shot = _Shot(1, 1, (1 << 85) | 17, low=True)
        self.assertIsNotNone(shot.reset(sim))
        frame = sim.frame(1)
        self.assertTrue(direct_threat(frame))
        self.assertLess(frame.ball[2], 100)
        with patch("neural_save_lessons._trial") as trial, \
                patch("neural_save_lessons.encode_flight", return_value=path):
            trial.side_effect = [("conceded", []), ("safe", [(frame, None)]), ("other", [])]
            for _ in range(2):
                case.retain(Idle(), rng, counts, lambda: None)
            self.assertFalse(case.retained)
            trial.side_effect = [("safe", [(frame, None)]), ("conceded", [])] * 8
            for _ in range(8):
                self.assertIsNone(case.lower(8, rng))
                case.retain(Idle(), rng, counts, lambda: None)
            self.assertTrue(all(call.args[1].low for call in trial.call_args_list))
        self.assertEqual(counts, {"save_keep_verified": 8})
        x, y = case.lower(88, rng)
        self.assertEqual((x[:, 0] == 1).sum(), 80)
        self.assertTrue((y[x[:, 0] == 0] == -1).all())
        with patch.object(case, "sample", return_value=path) as high:
            lessons.sample(2, rng, Idle())
            high.assert_called_once()
            case.retained.clear()
            lessons.sample(2, rng, Idle())
            high.assert_called_once()

    def test_both_sides_have_reachable_aerial_saves_after_real_concessions(self):
        for size, slot, seed in ((1, 0, 4204326763433778889), (1, 1, 8254080058410765857),
                                 (2, 0, 8515252040007817127), (2, 1, 1235010380352432305),
                                 (3, 0, 5394604273584379558), (3, 5, 2743541862949863757)):
            with self.subTest(size=size, slot=slot):
                sim = Simulation(1, size, reference=True)
                shot = _Shot(size, slot, (1 << 84) | seed)
                result, steps = _trial(sim, shot, lambda: None, driver=NeuralTeam(Idle()))
                self.assertTrue(direct_threat(steps[0][0]))
                self.assertEqual(result, "conceded")
                self.assertEqual(_trial(sim, shot, lambda: None)[0], "conceded")
                choices = _proposals(steps)
                self.assertLessEqual(len(choices), 3)
                for start, flight in choices:
                    result, save = _trial(sim, shot, lambda: None, prefix=steps[:start], flight=flight)
                    if result == "safe":
                        break
                self.assertEqual(result, "safe")
                self.assertEqual([c for _, c in steps[:start]], [c for _, c in save[:start]])
                self.assertEqual([c.jump for _, c in save[start:start+5]], [True, True, True, False, True])
                self.assertFalse(save[-1][0].me.grounded)
                self.assertGreaterEqual(save[-1][0].ball[2], 270)
                self.assertGreaterEqual(sim.frame(slot).time - save[-1][0].time, 1.)
                self.assertFalse(any(sim.frame(slot).scores))
                self.assertFalse(direct_threat(sim.frame(slot)))

    def test_student_success_interruption_or_idle_escape_cannot_supply_a_correction(self):
        for results in (["safe"], ["other"], ["conceded", "other"], ["conceded", "safe", "other"]):
            case = SaveLessons()
            counts = Counter()
            with patch("neural_save_lessons._trial", side_effect=[(r, []) for r in results]), \
                    patch("neural_save_lessons._proposals", return_value=[(2, object())]):
                case.practice(Idle(), Random(4), counts, lambda: None)
            self.assertEqual(counts["save_lesson_attempts"], 1)
            self.assertEqual(counts["save_lesson_student"], int(results[0] == "safe"))
            self.assertEqual(counts["save_lesson_verified"], 0)
            self.assertEqual(counts["save_lesson_frames"], 0)
            self.assertFalse(case.paths)

    def test_uncued_takeoff_and_history_are_retained_without_repeating_padding(self):
        case = SaveLessons()
        counts = Counter()
        rng = Random(928)
        self.assertIsNone(case.sample(16, rng))
        for _ in range(50):
            case.practice(Idle(), rng, counts, lambda: None)
            if len(case.paths) == 8:
                break
        self.assertEqual(counts["save_lesson_verified"], 8)
        self.assertEqual(counts["save_lesson_student"], 0)
        self.assertEqual(counts["save_lesson_frames"], sum(len(x) for x, _ in case.paths.values()))
        self.assertTrue(all(shot.seed.bit_length() == 85 for shot in case.paths))
        self.assertIsNone(case.sample(0, rng))
        x, y = case.sample(72, rng)
        self.assertEqual(x.shape, (72, INPUTS))
        self.assertEqual(y.shape, (72, 8))
        self.assertTrue((y[:, [0, 1, 7]] == -1).all())
        active = (y >= 0).any(1)
        self.assertEqual(active.sum(), 40)
        self.assertEqual(len(np.unique(x[active], axis=0)), 40)
        self.assertTrue((x[~active] == 0).all())
        self.assertEqual(((x[:, 35] == 1) & (y[:, 5] == 1)).sum(), 8)
        self.assertEqual((y[:, 5] == 1).sum(), 24)
        self.assertEqual((y[:, 5] == 0).sum(), 16)
