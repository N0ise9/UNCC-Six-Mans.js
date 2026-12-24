"""Frame selection may change practice, never grades or recorded ball flight."""
from unittest import TestCase

import numpy as np
import torch

from academy_ball import LIVE_GOALS
from academy_decisions import Decisions
from academy_episode import episode
from academy_feedback import PracticeMemory, decision_count, measures, training_windows
from academy_mechanics import learn
from academy_suite import ORDER, curriculum
from neural_features import INPUTS, OBJECTIVES


def play(key="power_shot"):
    states = np.zeros((12, INPUTS), np.float32)
    states[:, OBJECTIVES[key]] = 1.
    states[3, 8] = 1.  # Decision 2 hit the ball, observed before decision 3.
    actions = np.ones((12, 8), np.float32)
    actions[3:, 1] = 0.
    return dict(states=states, actions=actions, proposals=1, success=True, progress=1.,
                error=.25, seconds=.8, efficiency=.8, stability=.95)


class CreditTests(TestCase):
    def test_only_single_strike_goals_stop_teaching_at_the_touch(self):
        # Adding a live goal requires a decision about which touch is final.
        single = {"placement", "power_shot", "flip_shot", "hook_shot", "air_roll_shot",
                  "reverse_aerial", "wall_shot", "ceiling_shot", "doomsee", "kuxir"}
        self.assertEqual(LIVE_GOALS, single | {"air_bump"})
        for key in ORDER[1:]:
            with self.subTest(key=key):
                row = play(key)
                n = 3 if key in single else 12
                self.assertEqual(decision_count(row), n)
                [(example, gain)] = training_windows([(row, .7)])
                self.assertEqual(gain, .7)
                np.testing.assert_array_equal(example["actions"], row["actions"][:n])
                np.testing.assert_array_equal(example["states"], row["states"][:n])
                self.assertEqual(len(row["actions"]), 12)
                row["states"][3, 8] = 0.
                self.assertEqual(decision_count(row), 12)
        self.assertEqual(decision_count(play("joint_pass"), 3), 4)

    def test_real_shot_grades_and_records_all_the_way_to_goal_but_retry_is_earlier(self):
        row = episode("power_shot", 1, 462003, 1.)
        self.assertTrue(row["success"])
        n = decision_count(row)
        self.assertGreater(n, 1)
        self.assertLess(n, len(row["actions"]))
        self.assertEqual(row["states"][n, 8], 1.)
        self.assertFalse(row["states"][:n, 8].any())
        skill, stage = curriculum("power_shot"), dict(level=7, practiceRadius=2.)
        grade = measures(skill, stage, [row])[0]
        args = [("power_shot", 1, i, 1.) for i in range(100)]
        ticks = Decisions(None, args, [row]*len(args)).change
        self.assertEqual(set(ticks), set(range(n)))
        [(window, _)] = training_windows([(row, 1.)])
        self.assertEqual(grade, measures(skill, stage, [row])[0])
        self.assertEqual(window["seconds"], row["seconds"])
        self.assertGreater(row["seconds"], n/15)

    def test_optimizer_ignores_opposite_post_contact_steering(self):
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = torch.nn.Linear(1, 24, bias=False)
                torch.nn.init.zeros_(self.net.weight)

            def forward(self, states):
                return self.net(states[:, :1]).view(-1, 8, 3)

        row = play()
        row["states"][:, 0] = 1.
        row["actions"][:3, 1] = 2.
        model = Policy()
        learn(model, torch.optim.SGD(model.parameters(), lr=.1), [(row, 1.)], 33, steps=1)
        self.assertEqual(int(model.net.weight.view(8, 3)[1].argmax()), 2)
        self.assertTrue((row["actions"][3:, 1] == 0.).all())

    def test_only_persistent_matched_gaps_get_a_bounded_non_rehearsed_hint(self):
        # Use a possession drill to check that this applies beyond shooting.
        stage = dict(level=7, practiceRadius=2., successes=6000, needed=6000)
        for condition in ("matched", "unmatched", "ambiguous", "unverified", "quota", "student passed"):
            with self.subTest(condition=condition):
                memory = PracticeMemory()
                actor, demo = play("control"), play("control")
                actor["error"] = .5 if condition == "student passed" else 4.
                demo["actions"][1, 1] = 1.25
                demo["actions"][2, 0] = 2.
                if condition == "unmatched":
                    demo["states"][1, 9] = .3
                if condition == "ambiguous":
                    demo["actions"][1, 6] = 0.
                if condition == "unverified":
                    demo["efficiency"] = .1
                course = dict(stage, successes=5999) if condition == "quota" else stage
                for i in range(4):
                    report, _, _, examples, steps, stats = memory.examples(
                        curriculum("control"), course, [actor], [actor], [demo])
                    hints = [(item, w) for item, w in examples if "success" not in item]
                    self.assertEqual(bool(hints), condition == "matched" and i == 3)
                    self.assertTrue(all("success" in item for item, _ in memory.recent))
                    if hints:
                        [(item, w)] = hints
                        self.assertTrue(0. < w <= .0125)
                        self.assertEqual((report["passed"], stats["verified"], steps), (0, 4, 2))
                        np.testing.assert_array_equal(item["actions"], [[-100, 1.25]+[-100]*6])
