"""A learned wall clearance must survive fresh physics with no instructor."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_outlet_aim import OutletAim
from academy_save_aim import SKILLS, SaveAim, _slot, plan_saves
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained


class SaveAimTests(TestCase):
    @classmethod
    def setUpClass(cls):
        teacher = Instruction(7, 2., 3)
        cls.demos = {k: [teacher.demonstrate(a) for _, a in starts(k, 1, 26122661, 36)]
                     for k in SKILLS}

    def test_ordinary_save_weights_are_separate_and_old_checkpoints_still_load(self):
        model = untrained()
        old = {k: v for k, v in model.state_dict().items() if not k.startswith("wall_save_aim.")}
        ordinary = {k: v.clone() for k, v in old.items() if k.startswith("save_aim.")}
        self.assertTrue(ordinary)
        model.load_state_dict(_upgrade(old))
        self.assertIsInstance(model.save_aim, OutletAim)
        self.assertIsInstance(model.wall_save_aim, SaveAim)
        self.assertFalse(model.wall_save_aim.examples.any())
        for name, value in ordinary.items():
            self.assertTrue(torch.equal(value, model.state_dict()[name]))

    def test_only_distinct_verified_examples_of_the_required_task_qualify(self):
        for i, key in enumerate(SKILLS):
            player = untrained()
            model = player.wall_save_aim
            good = next(row for row in self.demos[key] if row["success"] and row["error"] <= 2.)
            rejects = [dict(good, **change) for change in (
                dict(success=False), dict(error=2.01), dict(seconds=7.), dict(efficiency=.49),
                dict(stability=.49), dict(proposals=3, instructorAttempt=2))]
            no_jump = good["actions"].copy()
            no_jump[:, 5] = 0.
            rejects.append(dict(good, actions=no_jump))
            rejects.extend(self.demos[SKILLS[1-i]])
            model.fit(key, rejects, curriculum(key), FINAL)
            self.assertFalse(model.examples.any())
            model.fit(key, [good]*36, curriculum(key), FINAL)
            self.assertEqual(int(model.examples[i]), 1)
            self.assertIsNone(plan_saves(player, good["states"][:1]))

    def test_later_demos_cannot_evict_the_only_rare_yaw_or_pitch_correction(self):
        # Arrival coordinates and steering strength vary. A different jump,
        # boost or midair correction is a distinct transferable maneuver.
        for rare in ((5, 8, 6, 0, -1., 0.), (5, 4, 6, 0, 1., 0.), (2, 0, 2, 0, 0., .8)):
            bank = np.zeros((16, 14), dtype=np.float32)
            common = (3, 0, 4, 0, 0., 0.)
            for count in range(80):
                profile = rare if count == 0 else common
                sample = (count, 0., 0., 0., 0., 0., 0., *profile, .31+count/200.)
                bank[_slot(bank, count, sample)] = sample
            np.testing.assert_allclose(bank[0, 7:13], rare)
            self.assertGreaterEqual(np.count_nonzero(bank[:, 0] >= 64), 14)
            # The last copy itself may be replaced by fresher evidence.
            self.assertEqual(_slot(bank, 80, (0.,)*7 + rare + (.67,)), 0)

    def test_transfer_requires_a_surface_jump_and_real_near_wing_clear(self):
        player = untrained()
        for key in SKILLS:
            player.wall_save_aim.fit(key, self.demos[key], curriculum(key), FINAL)
        saved = untrained()
        saved.load_state_dict(player.state_dict())
        with patch("academy_wall_defense.plan", side_effect=AssertionError("Used teacher")), \
                patch("academy_wall_defense._profiles", side_effect=AssertionError("Used teacher profiles")):
            for key in SKILLS:
                args = [a for level in (1, 4, 7) for _, a in starts(key, level, 26122671, 9)]
                rows = episodes_batch(args, Decisions(saved, args))
                result = measures(curriculum(key), FINAL, rows)[0]
                self.assertGreaterEqual(result["passed"], len(rows)-1, (key, result))
                for row in rows:
                    if row["success"]:
                        self.assertTrue(row["actions"][:, 5].any())
                        self.assertGreater(np.max(np.abs(row["actions"][:, 1]-1.)), .2)
                single = episode(*args[0], controls(saved))
                np.testing.assert_array_equal(single["actions"], rows[0]["actions"])
