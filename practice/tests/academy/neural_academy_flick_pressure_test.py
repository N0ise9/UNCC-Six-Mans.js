"""Exercise varied high-speed catches, challenge timing and post-dodge contacts."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_flick_aim import FLICKS, _candidates
from academy_mechanics import Instruction, _upgrade
from academy_pressure_aim import _frame
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


def frozen_attempts(key, seed, count, indices):
    guide = Instruction(7, 2., 3)
    skill = curriculum(key)
    demos = [guide.demonstrate(a) for _, a in starts(key, 7, 2026123105, 36)]
    player = untrained()
    player.flick_aim.fit(key, demos, skill, FINAL)
    fields = [a for _, a in starts(key, 7, seed, count)]
    args = [fields[i] for i in indices]
    with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in assessment")), \
         patch("academy_flick._proposals", side_effect=AssertionError("Teacher timing in assessment")):
        rows = episodes_batch(args, Decisions(player, args))
    return args, rows, player


class FlickPressureTests(TestCase):
    def test_ninety_degree_takeoff_steer_transfers_and_the_turn_is_still_airborne(self):
        key = "flick_90"
        case = list(starts(key, 7, 2027010102, 180))[68][1]
        demo = Instruction(7, 2., 3).demonstrate(case)
        self.assertTrue(demo["success"])
        self.assertLessEqual(demo["error"], 2.)
        jumps = np.flatnonzero(demo["actions"][:, 5])
        self.assertEqual(jumps[-1]-jumps[0], 9)
        actions = demo["actions"].copy()
        self.assertLess(actions[0, 0], 1.)  # Brake before catching this short feed.
        self.assertNotEqual(actions[jumps[0]-1, 1], 1.)
        actions[jumps[0]-1, 1] = 1.
        it = iter(actions)
        neutral = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
        late = episode(*case, act=lambda _: next(it, neutral)[None])
        self.assertGreater(late["error"], 2.)

        # Paired failures retain a distinct repair with both inputs.
        player = untrained()
        bank = player.flick_aim
        i = FLICKS.index(key)
        bank.fit(key, [demo], curriculum(key), FINAL, trials=[late])
        self.assertEqual(int(bank.corrections[i]), 1)
        repair = bank.repairs[i, 0].numpy()
        self.assertEqual(repair[-2], actions[0, 0]-1.)
        self.assertEqual(abs(repair[-1]), 1.)
        np.testing.assert_array_equal(repair, bank.profiles[i, 0].numpy())
        frame = _frame(demo["states"][0], all_rivals=True)
        recalled = list(_candidates(frame, bank.profiles[i, :1].numpy(), repair[None]))
        np.testing.assert_array_equal(recalled[1], repair[6:])
        # A successful attempt, an unrelated field and an unverified
        # demonstration cannot supply a repair.
        for trial, teacher in ((demo, demo), (dict(late, states=late["states"][1:]), demo),
                               (late, dict(demo, success=False))):
            other = untrained().flick_aim
            other.fit(key, [teacher], curriculum(key), FINAL, trials=[trial])
            self.assertEqual(int(other.corrections[i]), 0)

    def test_delayed_release_beats_contest_without_shortening_the_required_wait(self):
        key = "delayed_flick"
        _, rows, _ = frozen_attempts(key, 2027010107, 198, (18, 49, 152))
        for row in rows:
            self.assertTrue(row["success"])
            self.assertLessEqual(row["error"], 2.)
            jumps = np.flatnonzero(row["actions"][:, 5])
            self.assertGreaterEqual(jumps[-1]-jumps[0], 6)

    def test_flick_bank_upgrade_keeps_earlier_examples_and_default_approach(self):
        player = untrained()
        state = player.state_dict()
        old = state["flick_aim.profiles"][..., :12].clone()
        old[2, 0, 6] = .25
        state["flick_aim.profiles"] = old
        state["flick_aim.examples"][2] = 38
        del state["flick_aim.repairs"], state["flick_aim.corrections"]
        player.load_state_dict(_upgrade(state))
        bank = player.flick_aim
        self.assertEqual(int(bank.examples[2]), 38)
        self.assertEqual(int(bank.corrections.sum()), 0)
        np.testing.assert_array_equal(bank.profiles[..., :12].numpy(), old.numpy())
        self.assertTrue((bank.profiles[..., 12] > 1.).all())
        self.assertTrue((bank.profiles[..., 13] == 0.).all())

    def test_tight_feed_needs_speed_control_and_a_quick_release_under_pressure(self):
        # The first defender can intercept the normal launch. The second feed
        # produces continuous contact if the car fails to ease off in time.
        args, rows, player = frozen_attempts("flick", 2026123104, 297, (22, 229, 2, 5, 83, 107, 137, 182, 278))
        self.assertEqual(measures(curriculum("flick"), FINAL, rows)[0]["passed"], len(rows))
        self.assertTrue(any(0. < row["actions"][0, 0] < 1. for row in rows))
        self.assertTrue(any(1. < row["actions"][0, 0] < 1.25 for row in rows))
        jumps = np.flatnonzero(rows[0]["actions"][:, 5])
        self.assertEqual(jumps[-1]-jumps[0], 3)
        self.assertEqual(rows[0]["actions"][jumps[-1]-1, 5], 0.)
        with patch("academy_flick._challenged", return_value=False):
            late = episodes_batch(args[:1], Decisions(player, args[:1]))[0]
        self.assertFalse(late["success"])

    def test_wait_for_angle_or_delay_while_releasing_before_the_challenge(self):
        for key, indices in (("flick_45", (41,)), ("flick_90", (34,)), ("delayed_flick", (20, 37, 44))):
            with self.subTest(skill=key):
                args, rows, _ = frozen_attempts(key, 2026123106, 54, indices)
                self.assertEqual(measures(curriculum(key), FINAL, rows)[0]["passed"], len(args))
                if key == "delayed_flick":
                    for row in rows:
                        jumps = np.flatnonzero(row["actions"][:, 5])
                        self.assertGreaterEqual(jumps[-1]-jumps[0], 6)
