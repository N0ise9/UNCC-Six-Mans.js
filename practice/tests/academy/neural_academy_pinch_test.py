"""Pinch instructors and learners must produce real controlled squeezes."""
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_pinch import SKILLS
from academy_pinch_aim import PinchAim, _frame, plan_pinches
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import untrained
from neural_specials import reset
from simulation import Simulation


class PinchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = curriculum("ground_pinch")
        cls.stage = dict(level=1, practiceRadius=cls.skill.levels[0].radius)
        guide = Instruction(1, cls.stage["practiceRadius"], 1)
        cls.demos = [guide.demonstrate(a) for _, a in starts("ground_pinch", 1, 22419, 36)]

    def test_needs_verified_distinct_attempts_and_restores_old_models(self):
        player = untrained()
        legacy = player.state_dict()
        prior = legacy["pinch.profiles"][..., :13].clone()
        prior[..., 12] = .37
        legacy["pinch.profiles"] = prior
        PinchAim.upgrade(legacy, "pinch.")
        PinchAim.upgrade(legacy, "pinch.")
        self.assertTrue(torch.equal(legacy["pinch.profiles"][..., :13], prior))
        self.assertFalse(legacy["pinch.profiles"][..., 13].any())
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("pinch.")}
        player.load_state_dict(_upgrade(old))
        good = next(r for r in self.demos if r["success"] and r["error"] < 2.)
        fails = [dict(good, **change) for change in (
            dict(success=False), dict(proposals=2), dict(error=180.), dict(seconds=9.),
            dict(efficiency=0.), dict(stability=0.))]
        player.pinch.fit("ground_pinch", fails, self.skill, self.stage)
        player.pinch.fit("wall_pinch", self.demos, self.skill, self.stage)
        self.assertEqual(int(player.pinch.examples.sum()), 0)
        player.pinch.fit("ground_pinch", [good]*36, self.skill, self.stage)
        self.assertEqual(int(player.pinch.examples.sum()), 1)
        self.assertIsNone(plan_pinches(player, good["states"][:1]))

    def test_later_direct_teacher_variant_is_not_an_edited_learner_path(self):
        good = next(r for r in self.demos if r["success"] and r["error"] < 2.)
        first = dict(good, success=False, error=180.)
        with patch("academy_mechanics.episode", side_effect=[first, dict(good)]) as teacher:
            guide = Instruction(1, self.stage["practiceRadius"], 3)
            later = guide.demonstrate(next(iter(starts("ground_pinch", 1, 22419, 9)))[1])
        self.assertEqual(teacher.call_count, 2)
        self.assertEqual(later["instructorAttempt"], 2)
        self.assertEqual(later["proposals"], 2)
        fit = PinchAim()
        unverified = dict(later)
        del unverified["instructorAttempt"]
        fit.fit("ground_pinch", [unverified, dict(later, proposals=3),
                                 dict(later, success=False), dict(later, error=180.)],
                self.skill, self.stage)
        self.assertEqual(int(fit.examples.sum()), 0)
        fit.fit("ground_pinch", [later, later], self.skill, self.stage)
        self.assertEqual(int(fit.examples.sum()), 1)

    def test_dodge_direction_is_not_a_counterturn_sample(self):
        from academy_pinch_aim import _sample
        good = next(r for r in self.demos if _sample("ground_pinch", r) is not None)
        pivot = int(_sample("ground_pinch", good)[8])
        actions = good["actions"].copy()
        actions[pivot, 5] = 1.
        self.assertIsNone(_sample("ground_pinch", dict(good, actions=actions)))

    def test_full_airborne_pose_is_available_and_untrained_aim_fails(self):
        for skill in SKILLS:
            case = (skill, 2, 2837, .95)
            f = _start(*case)[0].neural_frame(0)
            straight = episode(*case, lambda rows: np.tile([1, 1, 1, 1, 1, 0, 1, 0], (len(rows), 1)))
            self.assertFalse(straight["success"])
            m = _frame(straight["states"][0]).me
            self.assertFalse(m.grounded)
            for field in ("roll", "pitch", "yaw"):
                self.assertAlmostEqual(getattr(f.me, field), getattr(m, field), delta=1.e-5)

    def test_learned_turn_reaches_new_starts_without_the_teacher(self):
        player = untrained()
        player.pinch.fit("ground_pinch", self.demos, self.skill, self.stage)
        self.assertGreaterEqual(int(player.pinch.examples.sum()), 24)
        initial = {k: v.clone() for k, v in player.pinch.state_dict().items()}
        if torch.cuda.is_available():
            gpu = PinchAim().cuda()
            gpu.fit("ground_pinch", self.demos, self.skill, self.stage)
            for k, v in gpu.state_dict().items():
                torch.testing.assert_close(v.cpu(), initial[k], rtol=0., atol=0.)
        args = [a for _, a in starts("ground_pinch", 1, 44458, 9)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Teacher in assessment")), \
             patch("academy_pinch.demonstrate", side_effect=AssertionError("Used instructor")):
            rows = episodes_batch(args, Decisions(player, args))
            serial = episode(*args[0], controls(player))
        self.assertGreaterEqual(measures(self.skill, self.stage, rows)[0]["passed"], 7)
        np.testing.assert_array_equal(serial["actions"], rows[0]["actions"])
        for key, v in player.pinch.state_dict().items():
            self.assertTrue(torch.equal(v, initial[key]))

    def test_kuxir_needs_a_real_dodge_and_a_powered_goal_on_both_walls(self):
        from neural_specials import KUXIR_LAUNCH, KUXIR_FINISH
        guide = Instruction(7, 2., 3)
        fields = [a for _, a in starts("kuxir", 7, 2026122600, 54)]
        walls = set()
        for i in (23, 46, 50, 0, 1, 2):
            case = fields[i]
            with self.subTest(i=i):
                row = guide.demonstrate(case)
                self.assertTrue(row["success"])
                self.assertLessEqual(row["error"], 2.)
                x = row["states"]
                walls.add(np.sign(x[0, 19]))
                hit = np.flatnonzero(x[:, 8])[0]
                jumps = np.flatnonzero(row["actions"][:, 5])
                self.assertEqual(len(jumps), 1)
                self.assertTrue(1 <= hit - jumps[0] <= 4)
                self.assertGreaterEqual(np.linalg.norm(x[hit, 12:14])*216., KUXIR_LAUNCH)
                # Replay the controls with just the dodge removed.
                actions = row["actions"].copy()
                actions[:, 5] = 0.
                stream = iter(actions)
                idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                self.assertFalse(episode(*case, lambda _: next(stream, idle)[None])["success"])
                # The last observation precedes the goal. Measure speed
                # on the actual scoring step, including a shortened step.
                from academy_replay import Recording
                rec = Recording(case[1])
                frames = []
                add = rec.add

                def track(poses, cmd):
                    frames.append(poses[0])
                    add(poses, cmd)

                stream = iter(row["actions"])
                with patch.object(rec, "add", side_effect=track):
                    replay, = episodes_batch([case], lambda *_: [next(stream)], recordings={0: rec})
                self.assertTrue(replay["success"])
                self.assertGreater(frames[-1].scores[0], frames[0].scores[0])
                self.assertGreaterEqual(np.linalg.norm(frames[-1].velocity[:2])*.036, KUXIR_FINISH)
        self.assertEqual(walls, {-1., 1.})

    def test_kuxir_instructor_can_retime_both_turn_and_contact_for_direct_goals(self):
        fields = [a for _, a in starts("kuxir", 7, 2026122680, 9)]
        for i in (2, 5):
            with self.subTest(index=i):
                demo = episode(*fields[i])
                self.assertTrue(demo["success"])
                self.assertLessEqual(demo["error"], 2.)

    def test_instructor_beats_recovering_defenders_on_long_kuxir_feeds(self):
        fields = [a for _, a in starts("kuxir", 1, 2027010101, 9)]
        guide = Instruction(1, 2., 3)
        for index in (0, 6, 8):
            with self.subTest(index=index):
                demo = guide.demonstrate(fields[index])
                self.assertTrue(demo["success"])
                self.assertLessEqual(demo["error"], 2.)

    def test_kuxir_transfer_requires_the_shot_to_stay_fast(self):
        from neural_specials import pace
        self.assertEqual(pace((0., 2500., 5000.)), 90.)
        guide = Instruction(7, 2., 3)
        demos = [guide.demonstrate(a) for _, a in starts("kuxir", 7, 824652, 36)]
        player = untrained()
        player.pinch.fit("kuxir", demos, curriculum("kuxir"), dict(level=7, practiceRadius=2.))
        self.assertGreaterEqual(int(player.pinch.examples[-1]), 24)
        self.assertTrue(player.pinch.profiles[-1, :, 15].any())
        args = [a for _, a in starts("kuxir", 7, 824917, 9)]
        with patch("academy_kuxir.proposals", side_effect=AssertionError("Used instructor")):
            rows = episodes_batch(args, Decisions(player, args))
            self.assertTrue(all(r["success"] and r["error"] <= 2. for r in rows))
            for threshold in ("KUXIR_LAUNCH", "KUXIR_FINISH"):
                # Same replay, with just the respective speed gate out of reach.
                stream = iter(rows[1]["actions"])
                with patch("neural_specials."+threshold, 217.):
                    self.assertFalse(episode(*args[1], lambda _: next(stream)[None])["success"])

    def test_ground_pinch_corrects_a_wide_learned_line_in_the_real_arena(self):
        from dataclasses import replace
        from academy_pinch import aim
        from academy_pinch_aim import _candidates, _sample, _trim
        from neural_features import History
        key = "ground_pinch"
        source = next(iter(starts(key, 7, 824652, 99)))[1]
        bank = np.asarray([_sample(key, Instruction(7, 2., 3).demonstrate(source))])
        args = next(iter(starts(key, 7, 824917, 36)))[1]
        # Isolate the analog correction when a dodge is no longer available.
        frame = replace(_frame(History(key).observe(_start(*args)[0].neural_frame(0))), flip_available=False)
        path = aim(key, frame, _candidates(frame, bank, key))
        results = []
        with patch("academy_pinch.demonstrate", side_effect=AssertionError("Used instructor")):
            for plan in (path, _trim(key, frame, path)):
                inputs = iter([1., 1., 1+c.pitch, 1+c.yaw, 1+c.roll, 0., c.boost, 0.] for c in plan)
                results.append(episode(*args, lambda _: np.array([next(inputs)])))
        self.assertTrue(all(t["success"] for t in results))
        self.assertLess(results[1]["error"], results[0]["error"])

    def test_timed_dodge_changes_the_exit_of_a_wide_pinch(self):
        from academy_pinch import aim
        from academy_pinch_aim import _candidates, _sample, _trim
        from neural_features import History
        for key, index in (("ground_pinch", 28), ("wall_pinch", 3)):
            with self.subTest(skill=key):
                source = next(iter(starts(key, 7, 824652, 99)))[1]
                demo = Instruction(7, 2., 3).demonstrate(source)
                self.assertTrue(demo["success"])
                self.assertLessEqual(demo["error"], 2.)
                bank = np.asarray([_sample(key, demo)])
                args = list(starts(key, 7, 2026122702, 99))[index][1]
                frame = _frame(History(key).observe(_start(*args)[0].neural_frame(0)))
                self.assertTrue(frame.flip_available)
                with patch("academy_pinch.demonstrate", side_effect=AssertionError("Used instructor")):
                    path = _trim(key, frame, aim(key, frame, _candidates(frame, bank, key)))
                self.assertEqual(sum(c.jump for c in path), 1)

                def play(dodge):
                    inputs = iter([1., 1., 1+c.pitch, 1+c.yaw, 1+c.roll, dodge and c.jump, c.boost, 0.]
                                  for c in path)
                    return episode(*args, lambda _: np.array([next(inputs)]))

                # Both attempts actually run in the full arena. Releasing
                # jump while keeping the same axes must lose the finish.
                strike, coast = play(True), play(False)
                self.assertTrue(strike["success"])
                self.assertLessEqual(strike["error"], 2.)
                self.assertFalse(coast["success"] and coast["error"] <= 2.)

    def test_high_pressure_proposals_require_real_physics(self):
        for skill in SKILLS:
            with self.subTest(skill=skill):
                rows = [episode(*a) for _, a in starts(skill, 7, 21124, 9)]
                self.assertTrue(any(row["success"] and row["error"] <= 2. for row in rows))
                if skill == "kuxir":
                    self.assertTrue(all(len(row["states"]) > 12 for row in rows if row["success"]))

    def test_each_side_has_varied_reachable_launch_windows(self):
        sim = Simulation(3, 1)
        for skill in SKILLS:
            for slot in (0, 1):
                windows = set()
                for seed in range(8):
                    reset(sim, 1, slot, skill, Random(seed), 1., academy=True)
                    f = sim.neural_frame(slot)
                    gap = f.ball[1]-f.me.pos[1]
                    windows.add(round(gap))
                    self.assertGreater(f.me.direction*gap, 200.)
                    self.assertGreater(f.me.pos[2], 150.)
                self.assertGreaterEqual(len(windows), 6)
