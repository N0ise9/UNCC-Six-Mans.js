"""Validate launch and wall approaches in the full field, including the exit angle."""
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_entry_aim import CAPACITY, _bands, _crossing, _design, _forecast, _retime, _slot
from arena import Controls
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import untrained
from neural_trials import reset_skill
from simulation import Simulation


class EntryTests(TestCase):
    def test_difficult_crossings_support_both_wall_and_air_takeoffs(self):
        for key, level, minimum in (("wall", 6, 9), ("wall", 7, 8), ("aerial", 7, 9)):
            with self.subTest(skill=key, level=level):
                skill = curriculum(key)
                stage = dict(level=level, practiceRadius=skill.levels[level-1].radius)
                guide = Instruction(level, stage["practiceRadius"], 3)
                rows = [guide.demonstrate(a) for _, a in starts(key, level, 2026122901, 9)]
                self.assertGreaterEqual(measures(skill, stage, rows)[0]["passed"], minimum)

    def test_run_up_and_wall_entry_produce_precise_upfield_hits(self):
        for key, level, minimum in (("aerial", 5, 6), ("aerial", 7, 8), ("wall", 7, 6)):
            with self.subTest(skill=key, level=level):
                skill = curriculum(key)
                course = dict(level=level, practiceRadius=skill.levels[level-1].radius)
                guide = Instruction(level, course["practiceRadius"], candidates=3)
                cases = [args for _, args in starts(key, level, 2026122441, 9)]
                rows = [guide.demonstrate(args) for args in cases]
                result = measures(skill, course, rows)[0]
                self.assertGreaterEqual(result["passed"], minimum, result)
                # Replay only the actual inputs. A preview cannot grant contact
                # or supply a result for the attempt being evaluated.
                for args, row in zip(cases, rows):
                    if not measures(skill, course, [row])[0]["passed"]:
                        continue
                    commands = iter(row["actions"])
                    with patch("academy_entry.approach", side_effect=AssertionError("Used instructor")):
                        replay = episode(*args, lambda x: next(commands)[None])
                    self.assertTrue(replay["success"])
                    self.assertAlmostEqual(replay["error"], row["error"])
                    np.testing.assert_array_equal(replay["actions"], row["actions"])
                    break

    def test_verified_approaches_transfer_without_the_instructor(self):
        player = untrained()
        old = {k: v for k, v in player.state_dict().items() if not k.startswith("entry_aim.")}
        player.load_state_dict(_upgrade(old))
        self.assertFalse(player.entry_aim.examples.any())
        stage = dict(level=7, practiceRadius=2.)
        guide = Instruction(7, 2., 3)
        for index, key in enumerate(("aerial", "wall")):
            with self.subTest(skill=key):
                skill = curriculum(key)
                demos = [guide.demonstrate(a) for _, a in starts(key, 7, 620503, 45)]
                bank = player.entry_aim
                bank.fit(key, [dict(d, success=False) for d in demos], skill, stage)
                bank.fit(key, [dict(d, error=2.01) for d in demos], skill, stage)
                self.assertEqual(int(bank.examples[index]), 0)
                bank.fit(key, demos, skill, stage)
                count = int(bank.examples[index])
                self.assertGreaterEqual(count, 24)
                bank.fit(key, demos, skill, stage)
                self.assertEqual(int(bank.examples[index]), count)
                args = [a for _, a in starts(key, 7, 620504, 9)]
                with patch("academy_entry.approach", side_effect=AssertionError("Used instructor")), \
                     patch("academy_episode._Proposal", side_effect=AssertionError("Used instructor")):
                    rows = episodes_batch(args, Decisions(player, args))
                    serial = episode(*args[0], controls(player))
                self.assertGreaterEqual(measures(skill, stage, rows)[0]["passed"], 7)
                np.testing.assert_array_equal(rows[0]["actions"], serial["actions"])
                self.assertEqual(int(bank.examples[index]), count)

    def test_airborne_practice_preserves_the_cross_and_needs_an_active_turn(self):
        sim = Simulation(1, 2)
        count = 0
        for seat in (0, 1):
            for seed in range(15):
                def place(bounded):
                    reset_skill(sim, 2, seat, "aerial", Random(seed), .28, approaches=True,
                                flight_entry=bounded)
                    return sim.frame(seat)
                before, after = place(False), place(True)
                self.assertEqual(before.ball, after.ball)
                self.assertEqual(before.velocity, after.velocity)
                self.assertEqual(before.me.vel, after.me.vel)
                self.assertEqual(before.me.yaw, after.me.yaw)
                self.assertEqual(before.me.pos[1:], after.me.pos[1:])
                if after.me.grounded:
                    self.assertEqual(before.me.pos, after.me.pos)
                else:
                    count += int(before.me.pos != after.me.pos)
                    self.assertFalse(after.flip_available)
        self.assertGreater(count, 10)
        cases = [a for _, a in starts("aerial", 1, 58979, 18)]
        guide = Instruction(1, curriculum("aerial").levels[0].radius, 3)
        demos = [guide.demonstrate(a) for a in cases]
        airborne = [(a, d) for a, d in zip(cases, demos) if not d["states"][0, 35]]
        self.assertGreaterEqual(len(airborne), 6)
        self.assertTrue(all(d["success"] for _, d in airborne))
        for args, _ in airborne:
            blind = episode(*args, lambda x: np.array([[2., 1., 1., 1., 1., 0., 1., 0.]]))
            self.assertFalse(blind["success"])

    def test_sparse_high_launch_survives_nearer_incompatible_examples(self):
        frames = (_start(*a)[0].frame(0) for _, a in starts("aerial", 7, 510202, 18))
        frame = next(f for f in frames if f.me.grounded and f.ball[2] > 800.)
        # A compatible launch must remain available even when the rest of
        # the bank contains nearer examples of starts already in the air.
        poses = np.tile(_design(frame, "aerial")[1], (48, 1))
        poses[:-1, -1] = 0.
        poses[-1, 0] += 4.
        moves = np.zeros((48, 36, 6))
        moves[-1, :, 0] = moves[-1, :, 5] = 1.
        moves[-1, :3, 2] = moves[-1, :3, 4] = moves[-1, 4, 4] = 1.
        with patch("academy_entry_aim._preview", return_value=([Controls()], 0, 0.)) as preview:
            self.assertIsNone(_forecast(frame, "aerial", poses[:-1], moves[:-1]))
            preview.assert_not_called()
            self.assertTrue(_forecast(frame, "aerial", poses, moves))
            self.assertTrue(preview.call_args.args[-1][0].jump)
        # Retarget the flight without making a second jump out of a
        # single-jump demo, or converting its neutral jump into a dodge.
        path = [Controls(1., jump=i < 3 or i == 4, boost=True,
                         pitch=1. if i < 3 else 0.) for i in range(30)]
        self.assertIsNone(_crossing(frame, path[:4], 0, 1.35))
        flight, _, _ = _crossing(frame, path, 0, 1.35)
        self.assertEqual(flight[4], path[4])
        self.assertTrue(any(c.yaw for c in flight))

    def test_one_launch_type_cannot_evict_another_during_later_levels(self):
        # Begin with a full, older bank containing only high takeoffs.
        bank = untrained().entry_aim
        bank.examples[0] = CAPACITY
        poses = bank.poses[0].numpy()
        poses[:, 3] = 4.1
        poses[:, -1] = 3.
        self.assertTrue(bank.needs_airborne())
        kinds = _bands(poses)
        for i, kind in enumerate([0]*64 + [1]*300 + [2]*300 + [3]*4096):
            j = _slot(i + CAPACITY, kinds, kind)
            poses[j, 3] = 4.1 if kind == 3 else 2.5
            poses[j, -2:] = (3. if kind == 1 else 0., 3. if kind else 0.)
            kinds[j] = kind
        np.testing.assert_array_equal(kinds, _bands(poses))
        np.testing.assert_array_equal(np.bincount(kinds), [64, 64, 64, 64])
        self.assertFalse(bank.needs_airborne())

    def test_braking_before_takeoff_still_requires_a_real_aimed_touch(self):
        args = [a for _, a in starts("aerial", 4, 2661250, 108)]
        # A high ball, an approach from the ground and little horizontal room.
        # Use a verified ascent from another field, then apply only the
        # retimed controls with the instructor disabled.
        guide = Instruction(7, 2., 3)
        for _, source in starts("aerial", 7, 622526, 18):
            demo = guide.demonstrate(source)
            x = demo["states"][0]
            if demo["success"] and demo["error"] <= 2 and x[35] and x[11] > .13:
                break
        else:
            self.fail("Missing qualified high takeoff")
        commands = [Controls(t-1., s-1., p-1., y-1., jump=bool(j), boost=bool(b))
                    for t, s, p, y, r, j, b, h in demo["actions"]]
        jump = next(i for i, c in enumerate(commands) if c.jump)
        for index in (4, 8, 31, 32):
            arg = args[index]
            frame = _start(*arg)[0].frame(0)
            path = _retime(frame, {jump: commands}, None, 180.)
            self.assertTrue(frame.me.grounded)
            self.assertGreater(frame.ball[2], 260.)
            self.assertTrue(path)
            self.assertLess(path[0].throttle, 0.)
            actions = iter([[1+c.throttle, 1+c.steer, 1+c.pitch, 1+c.yaw, 1., c.jump, c.boost, 0.] for c in path])
            with patch("academy_entry.approach", side_effect=AssertionError("Used instructor")):
                row = episode(*arg, lambda _: np.asarray([next(actions, [1.,1.,1.,1.,1.,0.,0.,0.])]))
            self.assertTrue(row["success"])
            self.assertLessEqual(row["error"], 2.)
            self.assertTrue(any(c.jump for c in path))
