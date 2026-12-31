"""Both cars use their own role observations on previously unseen team fields."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_joint_aim import RECEIVER, _profiles, plan_teams
from academy_mechanics import Instruction, _upgrade, controls
from academy_replay import Recording
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class CoordinatedAimTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("joint_pass")
        guide = Instruction(1, cls.skill.levels[0].radius, 3)
        cls.demos = [guide.demonstrate(a) for _, a in starts("joint_pass", 1, 241210, 36)]

    def test_missing_weak_or_repeated_plays_cannot_unlock_joint_control(self):
        player = untrained()
        state = {k: v for k, v in player.state_dict().items() if not k.startswith("joint_aim.")}
        player.load_state_dict(_upgrade(state))
        model = player.joint_aim
        row = next(r for r in self.demos if "joint" in r and measures(self.skill, FINAL, [r])[0]["passed"])
        weak = [dict(row, **bad) for bad in (dict(success=False), dict(error=2.1), dict(seconds=10.),
                                            dict(efficiency=.1), dict(stability=.1))]
        weak.append({k: v for k, v in row.items() if k != "joint"})
        no_touch = row["states"].copy()
        no_touch[:, 8] = 0.
        weak.append(dict(row, states=no_touch))
        model.fit(weak, self.skill, FINAL)
        self.assertEqual(int(model.examples), 0)
        model.fit([row]*32, self.skill, FINAL)
        self.assertEqual(int(model.examples), 1)
        self.assertIsNone(plan_teams(player, row["states"][:2]))

    def test_qualified_pairs_transfer_without_an_instructor_or_exam_learning(self):
        player = untrained()
        player.joint_aim.fit(self.demos, self.skill, FINAL)
        self.assertGreaterEqual(int(player.joint_aim.examples), 24)
        saved = {k: t.clone() for k, t in player.joint_aim.state_dict().items()}
        args = [a for _, a in starts("joint_pass", 1, 241251, 27)]
        recordings = {i: Recording(a[1]) for i, a in enumerate(args)}
        with patch("academy_passing.joint_release", side_effect=AssertionError("Used instructor")):
            rows = episodes_batch(args, Decisions(player, args), recordings=recordings)
            for i in (0, 7):
                single = episode(*args[i], controls(player))
                np.testing.assert_array_equal(rows[i]["actions"], single["actions"])
        self.assertGreaterEqual(measures(self.skill, FINAL, rows)[0]["passed"], 25)
        self.assertEqual({r.receiver_slot for r in recordings.values()}, {2, 4})
        for i, row in enumerate(rows):
            self.assertNotIn("joint", row)
            runner = recordings[i].receiver_slot // 2
            self.assertTrue(row["states"][runner, RECEIVER[1]])
            if row["success"]:
                hits = np.flatnonzero(row["states"][:, 8])
                self.assertEqual((hits[:2] % args[i][1]).tolist(), [0, runner])
        for k, tensor in player.joint_aim.state_dict().items():
            self.assertTrue(torch.equal(tensor, saved[k]))
        # Leave the receiver idle. A precise launch alone cannot complete the drill.
        i = next(i for i, row in enumerate(rows) if row["success"])
        commands = iter(rows[i]["actions"].reshape(-1, args[i][1], 8))
        idle = np.tile([1., 1., 1., 1., 1., 0., 0., 0.], (args[i][1], 1))
        def stationary(x):
            actions = next(commands, idle).copy()
            actions[x[:, RECEIVER[1]] > 0] = idle[0]
            return actions
        self.assertFalse(episode(*args[i], stationary)["success"])

    def test_single_pace_bank_can_adapt_both_sides_of_the_pass(self):
        # A bank full of early-level successes may have seen only one
        # release pace. Widen the search only after the learned pair.
        bank = np.zeros((24, 13))
        bank[:, 10:] = (1150., .52, 870.)
        choices = list(_profiles(bank, np.zeros(10)))
        self.assertEqual(choices[0], (1150., .52, 870.))
        self.assertTrue(any(pace < 1150. for pace, _, _ in choices))
        self.assertTrue(any(pace > 1150. for pace, _, _ in choices))
        self.assertTrue(all((delay, speed) in {(d, s) for p, d, s in choices if p == 1150.}
                            for _, delay, speed in choices))
