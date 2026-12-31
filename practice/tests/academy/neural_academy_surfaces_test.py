"""Verify surface shots and distinct airborne resets with the native simulator."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class SurfaceTests(TestCase):
    def test_recheck_stall_and_wall_timing_on_unseen_flights(self):
        player = untrained()
        guide = Instruction(7, 2., 3)
        for key, bank, indices in (
            ("chain_reset", player.reset_aim, (7, 12, 19, 27, 31, 37, 40, 42, 53)),
            ("musty_wall", player.musty_aim, (2, 5, 8, 10, 17, 26, 32, 44, 53)),
        ):
            with self.subTest(skill=key):
                skill = curriculum(key)
                demos = [guide.demonstrate(a) for _, a in starts(key, 7, 2026122990, 36)]
                bank.fit(key, demos, skill, FINAL)
                fields = list(starts(key, 7, 2026122991, 54))
                args = [fields[i][1] for i in indices]
                with patch("academy_episode._Proposal", side_effect=AssertionError("Teacher in assessment")), \
                     patch("academy_resets.demonstrate", side_effect=AssertionError("Teacher stall")), \
                     patch("academy_musty.demonstrate", side_effect=AssertionError("Teacher launch")):
                    rows = episodes_batch(args, Decisions(player, args))
                self.assertEqual(measures(skill, FINAL, rows)[0]["passed"], len(args))

    def test_keep_learned_profiles_separate_and_verify_fresh_contacts(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items()
               if not k.startswith(("musty_aim.", "reset_aim.", "carry_aim.", "trick_aim."))}
        player.load_state_dict(_upgrade(old))
        for key, aim, slot in (("musty_wall", player.musty_aim, 0),
                               ("musty_ceiling", player.musty_aim, 1),
                               ("chain_reset", player.reset_aim, 0)):
            with self.subTest(skill=key):
                skill = curriculum(key)
                demos = [dict(episode(*args), proposals=1)
                         for _, args in starts(key, 7, 2026122409, 36)]
                good = next(row for row in demos if row["success"] and row["error"] < 2.)
                aim.fit(key, [dict(good, success=False), dict(good, proposals=2),
                              dict(good, error=2.1), dict(good, stability=.1)], skill, FINAL)
                self.assertEqual(int(aim.examples[slot]), 0)
                aim.fit(key, demos, skill, FINAL)
                self.assertGreaterEqual(int(aim.examples[slot]), 24)
                snapshot = untrained()
                snapshot.load_state_dict(player.state_dict())
                args = [a for _, a in starts(key, 7, 2026122462, 18)]
                with patch("academy_episode._Proposal", side_effect=AssertionError("teacher in exam")):
                    rows = episodes_batch(args, Decisions(snapshot, args))
                for k, t in player.state_dict().items():
                    self.assertTrue(torch.equal(t, snapshot.state_dict()[k]))
                result = measures(skill, FINAL, rows)[0]
                self.assertGreaterEqual(result["passed"], 13, result)

    def test_removing_dodge_prevents_credit(self):
        for key in ("musty_wall", "musty_ceiling", "chain_reset", "ceiling_shot"):
            with self.subTest(skill=key):
                for _, args in starts(key, 7, 2026122418, 9):
                    row = episode(*args)
                    if row["success"]:
                        break
                self.assertTrue(row["success"])
                actions = row["actions"].copy()
                # Leave the launch and every steering correction intact.
                jumps = np.flatnonzero(actions[:, 5])
                self.assertTrue(len(jumps))
                actions[jumps[-1], 5] = 0.
                stream = iter(actions)
                coast = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                replay = episode(*args, lambda states: next(stream, coast)[None, :])
                self.assertFalse(replay["success"])
