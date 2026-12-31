"""Verify that defensive clears require steering, a real threat and a safe result."""
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_deflections import _threat
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_outlet import HOLD, approach, demonstrate, _forecast
from academy_outlet_aim import OutletAim, plan_outlets
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained
from neural_features import OBJECTIVES
from neural_trials import reset_skill
from neural_watch import _prepare
from simulation import Simulation


KEY = "defense"


class OutletTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum(KEY)
        guide = Instruction(7, 2., 1)
        cls.rows = [guide.demonstrate(case) for _, case in starts(KEY, 2, 245951, 45)]

    def test_load_old_model_and_learn_only_distinct_verified_defensive_cuts(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("outlet.")}
        player.load_state_dict(_upgrade(old))
        good = next(row for row in self.rows if row["success"] and row["error"] <= 2.)
        bad = [dict(good, **change) for change in (
            dict(success=False), dict(error=2.01), dict(proposals=2), dict(seconds=5.1),
            dict(stability=.49), dict(efficiency=.49))]
        bad.append({k: v for k, v in good.items() if k != "proposals"})
        other = good["states"].copy()
        other[:, OBJECTIVES[KEY][1]] = 0.
        bad.append(dict(good, states=other))
        player.outlet.fit(bad, self.skill, FINAL)
        self.assertEqual(int(player.outlet.examples), 0)
        player.outlet.fit([good]*25, self.skill, FINAL)
        player.outlet.fit([good], self.skill, FINAL)
        self.assertEqual(int(player.outlet.examples), 1)
        self.assertIsNone(plan_outlets(player, good["states"][:1]))

    @skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_repeated_updates_match_on_cpu_and_cuda(self):
        cpu, gpu = OutletAim(), OutletAim().cuda()
        for rows in (self.rows[:24], self.rows[16:]):
            for model in (cpu, gpu):
                model.fit(rows, self.skill, FINAL)
        self.assertGreaterEqual(int(gpu.examples), 40)
        for key, tensor in gpu.state_dict().items():
            self.assertTrue(tensor.is_cuda)
            torch.testing.assert_close(tensor.cpu(), cpu.state_dict()[key], atol=0., rtol=0.)

    def test_frozen_learner_clears_new_threats_without_the_instructor(self):
        player = untrained()
        player.outlet.fit(self.rows, self.skill, FINAL)
        saved = untrained()
        saved.load_state_dict(player.state_dict())
        args = [a for level in (1, 2, 5, 7) for _, a in starts(KEY, level, 4238105, 18)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Used an instructor")), \
             patch("academy_outlet.demonstrate", side_effect=AssertionError("Used a demonstration")):
            rows = episodes_batch(args, Decisions(saved, args), diagnose=True)
            single = episode(*args[0], controls(saved))
        report = measures(self.skill, FINAL, rows)[0]
        self.assertGreaterEqual(report["passed"]/len(rows), .98, report)
        np.testing.assert_array_equal(rows[0]["actions"], single["actions"])
        for key, buf in saved.outlet.state_dict().items():
            self.assertTrue(torch.equal(buf, player.outlet.state_dict()[key]))
        first = rows[0]["states"][:1].copy()
        for stop in ("touch", "expired", "demolished", "other"):
            with self.subTest(stop=stop):
                apply = plan_outlets(saved, first)
                action = np.zeros((1, 8), np.float32)
                apply(first, action, [0], 0)
                self.assertEqual(action[0, 6], 1.)
                action[:] = .25
                changed = first.copy()
                if stop == "touch":
                    changed[0, 8] = 1.
                elif stop == "demolished":
                    changed[0, 36] = 1.
                elif stop == "other":
                    changed[0, OBJECTIVES[KEY][1]] = 0.
                apply(changed, action, [0], HOLD if stop == "expired" else 1)
                self.assertTrue((action == .25).all())

    def test_fast_shots_keep_variety_and_target_on_both_teams(self):
        sim = Simulation(88, 1)
        for slot in (0, 1):
            depths = set()
            for seed in range(18):
                reset_skill(sim, 1, slot, KEY, Random(seed), 1., approaches=True)
                raw = sim.frame(slot)
                reset_skill(sim, 1, slot, KEY, Random(seed), 1., approaches=True, outlet=True)
                start = sim.frame(slot)
                def target(frame):
                    t = (-5120.*frame.me.direction-frame.ball[1])/frame.velocity[1]
                    return frame.ball[0]+t*frame.velocity[0]
                depths.add(round(start.ball[1]))
                self.assertAlmostEqual(target(raw), target(start), delta=.01)
                self.assertEqual(start.velocity[1:], raw.velocity[1:])
                self.assertTrue(_threat(start))
                line = demonstrate(start, 0)
                self.assertIsNotNone(line)
                angle, valid = _forecast(start, approach(start)[0], line)
                self.assertTrue(valid)
                self.assertLessEqual(abs(angle), 2.)
            self.assertGreaterEqual(len(depths), 15)

    def test_academy_changes_leave_the_frozen_transfer_fields_alone(self):
        sim = Simulation(12, 1)
        reset_skill(sim, 1, 0, KEY, Random(12), 1., approaches=True)
        original = sim.frame(0)
        legacy = _prepare(KEY, 1, 12, 1., {}, sim)[0].frame(0)
        self.assertEqual(original.ball, legacy.ball)
        self.assertEqual(original.me.pos, legacy.me.pos)
        academy = _start(KEY, 1, 12, 1.)[0].frame(0)
        self.assertNotEqual(academy.ball, legacy.ball)

    def test_saves_require_safe_follow_through_and_low_reserve_avoids_pickups(self):
        learner = untrained()
        old = {k: v for k, v in learner.state_dict().items()
               if not k.startswith(("save_aim.", "low_save_aim."))}
        learner.load_state_dict(_upgrade(old))
        guide = Instruction(7, 2., 1)
        for key, model in (("save", learner.save_aim), ("low_boost_save", learner.low_save_aim)):
            with self.subTest(key=key):
                demos = [guide.demonstrate(a) for level in (2, 7)
                         for _, a in starts(key, level, 293200+level, 36)]
                skill = curriculum(key)
                model.fit(self.rows, skill, FINAL)
                self.assertEqual(int(model.examples), 0)
                model.fit(demos, skill, FINAL)
                self.assertGreater(int(model.examples), 60)
                self.assertEqual(int(learner.outlet.examples), 0)
                args = [a for level in (1, 2, 7) for _, a in starts(key, level, 8054913, 18)]
                with patch("academy_outlet.demonstrate", side_effect=AssertionError("Instructor in test")), \
                     patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in test")):
                    results = episodes_batch(args, Decisions(learner, args), diagnose=True)
                    single = episode(*args[0], controls(learner))
                np.testing.assert_array_equal(results[0]["actions"], single["actions"])
                self.assertGreaterEqual(measures(skill, FINAL, results)[0]["passed"], 53)
                if key == "save":
                    jumps = 0
                    for row in results:
                        if row["success"]:
                            contact = np.flatnonzero(row["states"][:, 8])[0]
                            self.assertGreaterEqual(len(row["actions"])-contact, 6)
                            jumps += int(row["actions"][:contact, 5].any())
                    self.assertGreater(jumps, 0)
                else:
                    for row in results:
                        self.assertLess(row["states"][0, 34], .10)
                        self.assertFalse(row["actions"][:, 6].any())
                        self.assertEqual(row["checks"]["Avoid collecting boost before the save"][0], 2)
