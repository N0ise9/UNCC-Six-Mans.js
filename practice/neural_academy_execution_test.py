"""Development diagnostics describe the scorer without changing what qualifies."""
from unittest import TestCase

import numpy as np

from academy_episode import _attempt, episode, episodes_batch
from academy_execution import Execution, summarize
from academy_feedback import measures
from academy_suite import ORDER, curriculum


def demonstration(skill, seed, size, difficulty):
    run = _attempt(skill, size, seed, difficulty, scripted=True, diagnose=True)
    try:
        next(run)
    except StopIteration as done:
        return done.value
    raise AssertionError("Scripted demonstration requested policy inputs")


class ExecutionTests(TestCase):
    def test_blind_controls_do_not_complete_mechanics_on_varied_fields(self):
        # Use the actual Academy episode, including its teammates, rivals and
        # timing. Blind policies cannot use observations to adjust their inputs.
        for group, (size, difficulty) in enumerate(((1, .07), (2, .50), (3, .96))):
            for index, skill in enumerate(ORDER[1:]):
                players = max(2, size) if skill == "joint_pass" else size
                seed = 1 + group*850 + index
                for pattern in ("idle", "boost", "turn", "wiggle", "coast"):
                    ticks = iter(range(145))
                    def act(states):
                        tick = next(ticks)
                        steer = 2 if pattern == "turn" else 1
                        if pattern == "wiggle":
                            steer = 0 if tick % 2 else 2
                        active = pattern != "idle" and (pattern != "coast" or tick < 2)
                        return np.tile([2 if active else 1, steer, 1, 1, 1, 0, int(active), 0], (len(states), 1))
                    with self.subTest(skill=skill, seed=seed, pattern=pattern):
                        self.assertFalse(episode(skill, players, seed, difficulty, act)["success"])

    def test_all_mechanics_report_measured_steps_on_real_plays(self):
        for skill in ORDER[1:]:
            with self.subTest(skill=skill):
                attempts = [demonstration(skill, seed, max(2 if skill == "joint_pass" else 1, 1+seed%3),
                                          seed/9) for seed in range(4)]
                labels = set(attempts[0]["checks"])
                self.assertGreaterEqual(len(labels), 2)
                self.assertLessEqual(len(labels), 14)
                for attempt in attempts:
                    self.assertEqual(set(attempt["checks"]), labels)
                    if attempt["success"]:
                        self.assertEqual([k for k, (state, _) in attempt["checks"].items() if state != 2], [])
                summary = summarize(attempts, .5, 2., curriculum(skill).deadline)
                for check in summary["checks"]:
                    self.assertEqual(check["passed"] + check["unreached"]
                                     + sum(m["count"] for m in check["misses"]), len(attempts))

    def test_development_probes_do_not_change_inputs_scores_or_control_sequences(self):
        args = [("pathing", size, 1234 + size, .82) for size in (1, 2, 3)]
        def run(states, indices):
            return np.tile([2, 1, 1, 1, 1, 0, 1, 0], (len(states), 1))
        ordinary = episodes_batch(args, run)
        measured = episodes_batch(args, run, diagnose=True)
        spec = curriculum("pathing")
        self.assertEqual(*(measures(spec, dict(level=7, practiceRadius=2.), batch)[0]
                           for batch in (ordinary, measured)))
        for original, observed in zip(ordinary, measured):
            self.assertTrue(observed.pop("checks"))
            self.assertEqual(observed.pop("difficulty"), .82)
            self.assertEqual(original.keys(), observed.keys())
            for key in original:
                np.testing.assert_array_equal(original[key], observed[key])

    def test_misses_unreached_steps_and_overlapping_failures_have_separate_counts(self):
        trials = []
        for reached in (None, False, True):
            evidence = Execution("pathing")
            evidence.check("First", None, "No contact")
            evidence.check("First", reached, "Too late")
            evidence.check("First", None, "No contact")
            trials.append(dict(checks=evidence.rows, difficulty=.5, success=reached is True,
                               efficiency=.4, stability=.5, error=3., seconds=3.))
        result = summarize(trials, .5, 2., 6.)
        self.assertEqual(result["checks"], [dict(target="First", passed=1, unreached=1,
                                                 misses=[dict(reason="Too late", count=1)])])
        self.assertEqual(result["averages"], dict(precision=3., efficiency=.4))
