"""Wave Dash must work both from four wheels and from a falling recovery."""
from collections import Counter
from unittest import TestCase

import numpy as np

from academy_episode import _start, episode
from academy_feedback import measures
from academy_mechanics import cases, practice_cases
from academy_suite import curriculum


class WaveDashTests(TestCase):
    def test_full_jump_and_descent_both_meet_final_criteria(self):
        skill = curriculum("wave_dash")
        for size in (1, 2, 3):
            for seed in (10, 11):
                args = ("wave_dash", size, seed, 1.)
                sim, drill, _ = _start(*args)
                car = sim._cars[0].get_state()
                ground = bool(seed & 1)
                self.assertEqual(drill.task.ground_wave, ground)
                self.assertEqual(car.is_on_ground, ground)
                self.assertEqual(tuple(car.wheels_with_contact), (ground,) * 4)
                self.assertEqual(car.has_jumped, not ground)
                self.assertEqual(car.boost, 0)
                self.assertEqual(car.vel.z == 0, ground)
                trial = episode(*args)
                self.assertEqual(trial["start"], "ground" if ground else "airborne")
                result, _ = measures(skill, dict(level=7, practiceRadius=2.), [trial])
                self.assertEqual(result["passed"], 1)
                actions = trial["actions"]
                presses = np.flatnonzero(actions[:, 5])
                self.assertEqual(len(presses), 2 if ground else 1)
                if ground:
                    self.assertGreater(presses[1] - presses[0], 1)
                self.assertLess(actions[presses[-1], 2], .5)
                self.assertFalse(actions[:, 6].any())

    def test_skipping_release_or_dodge_never_passes(self):
        args = ("wave_dash", 2, 101, .6)
        demo = episode(*args)
        self.assertTrue(demo["success"])
        actions = demo["actions"]
        launch, dodge = np.flatnonzero(actions[:, 5])
        for fault in ("stay down", "hold jump", "skip dodge", "early flip", "no lift"):
            bad = actions.copy()
            if fault == "stay down":
                bad[:, 5] = 0
            elif fault == "hold jump":
                bad[launch:dodge+1, 5] = 1
            elif fault == "skip dodge":
                bad[dodge, 5] = 0
            elif fault == "early flip":
                bad[launch+2] = actions[dodge]
            else:
                bad[:, 2] = np.minimum(1., bad[:, 2])
            stream = iter(bad)
            outcome = episode(*args, lambda _: next(stream, bad[-1])[None, :])
            self.assertFalse(outcome["success"], fault)
            if fault == "stay down":
                self.assertEqual(outcome["progress"], 0.)
                self.assertGreater(outcome["error"], 35.)

    def test_practice_rehearsal_and_exams_balance_actual_entries(self):
        def check(batch, count):
            totals = Counter((group, seed & 1) for group, (_, _, seed, _) in batch)
            self.assertEqual(len(totals), 6)
            self.assertEqual(set(totals.values()), {count // 6})
        for seed in (80, 81):
            for tests in ([], [dict(qualified=False, seed="701")]):
                check(practice_cases("wave_dash", seed, dict(level=7, graduation=tests)), 24)
            check(cases("wave_dash", seed, 300, 3, None), 300)
            for mode in (0, 1, 2):
                check(cases("wave_dash", seed, 600, 7, mode), 600)

    def test_one_start_cannot_cover_for_the_other_at_graduation(self):
        skill = curriculum("wave_dash")
        state = dict(level=7, practiceRadius=2.)
        for weak in skill.starts:
            trials = [dict(start=skill.starts[i % 2], success=True, seconds=1., error=.1,
                           efficiency=1., stability=1., progress=1.) for i in range(300)]
            entries = [t for t in trials if t["start"] == weak]
            for trial in entries[:3]:
                trial["error"] = 3.
            score, _ = measures(skill, state, trials)
            self.assertTrue(skill.graduation_passes(score, 300))
            self.assertFalse(skill.graduation_passes(dict(score, starts={}), 300))
            partial, _ = measures(skill, state, [dict(trials[0], start=None), *trials[1:]])
            self.assertFalse(skill.graduation_passes(partial, 300))
            entries[3]["error"] = 3.
            score, _ = measures(skill, state, trials)
            self.assertEqual(score["passed"], 296)
            self.assertEqual(score["starts"][weak], [146, 150])
            self.assertFalse(skill.graduation_passes(score, 300))
