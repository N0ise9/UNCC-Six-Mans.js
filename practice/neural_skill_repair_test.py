"""Independent practice must isolate the player's contribution to a lost skill."""
from collections import Counter
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import RocketSim as rs
import torch

from arena import Car, Controls, Frame
from controller import _recover
from neural_examples import aerial, wall
from neural_features import CHANNELS, INPUTS, V4_WIDTH, V5_WIDTH, WIDTH, commands, labels
from neural_model import Agent
from neural_play import ScriptedTeam
from neural_skill_repair import Repairs, _target
from neural_trials import _car, run_skill


def parked(x):
    scores = torch.zeros(len(x), 8, 3)
    scores[:, :5, 1] = 1.
    return scores


def intercept(x):
    """A deterministic fixture to make a real, aimed ground shot in RocketSim."""
    scores = parked(x)
    scores[:, 0, 2] = 2.
    # Lead the moving ball by the remaining drive to bumper contact, then
    # approach from behind the strike line to the opposing goal.
    delta = x[:, 9:11] * 5200
    travel = (delta.norm(dim=1, keepdim=True) - 150.).clamp_min(0.) / 1600.
    point = delta + x[:, 12:14] * 6000 * travel
    behind = point + x[:, 19:21] * 5200
    behind[:, 1] -= 5200.
    offset = .2 * point.norm(dim=1, keepdim=True)
    target = point + offset * behind / behind.norm(dim=1, keepdim=True).clamp_min(1.)
    turn = (x[:, 25] * target[:, 1] - x[:, 26] * target[:, 0]) / target.norm(dim=1).clamp_min(1.)
    scores[:, 1, 2] = turn + .92
    scores[:, 1, 0] = .92 - turn
    scores[:, 6, 1] = 1.
    return scores


class SkillRepairTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.r = Repairs()
        self.student = Mock(action_logits=parked)
        self.counts = Counter()
        self.weights = Agent().state_dict()

    def register(self):
        self.r.register(2, 15, self.weights)
        self.r.teachers[2][1].action_logits = intercept

    def compare(self, seed=7):
        self.r.compare(self.student, Random(seed), self.counts, lambda: None)

    def test_real_pair_identical_training_start_only_measured_player_uncued(self):
        self.register()
        with patch("neural_skill_repair.run_skill", wraps=run_skill) as run:
            self.compare()
        first, second = run.call_args_list
        self.assertEqual(first.args[:4], second.args[:4])
        size, seed, slot, skill = first.args[:4]
        self.assertEqual((size, slot, skill), (2, 3, "ground"))
        self.assertLess(seed, 1 << 63)
        self.assertEqual(first.kwargs["difficulty"], second.kwargs["difficulty"])
        self.assertTrue(first.kwargs["strict"] and second.kwargs["strict"])
        self.assertEqual(first.args[-1].style, second.args[-1].style)
        self.assertEqual(self.counts["repair_2_ground_verified"], 1)
        x, y = self.r.lessons[2, "ground"][seed]
        self.assertEqual(len(x), self.counts["repair_frames"])
        for offset in (0, WIDTH):
            self.assertFalse(x[:, offset+V4_WIDTH:offset+V5_WIDTH].any())
        np.testing.assert_equal(x[2:, WIDTH:], x[:-2, :WIDTH])
        self.assertTrue((y[:, 2:5] == -1).all())
        self.assertTrue((y[:, 0] == 2).all())
        self.assertTrue((y[:, 6] == 1).all())
        # Repeating the same start cannot fill the bank or unlock sampling.
        self.compare()
        self.assertEqual(self.counts["repair_verified"], 1)
        self.assertIsNone(self.r.sample(8, Random(1)))

    def test_missing_teacher_student_success_or_failed_teacher_cannot_teach(self):
        with patch("neural_skill_repair.run_skill") as run:
            self.compare()
            run.assert_not_called()
        self.register()
        self.student.action_logits = intercept
        with patch("neural_skill_repair.run_skill", wraps=run_skill) as run:
            self.compare()
            run.assert_called_once()
        self.assertEqual(self.counts["repair_student"], 1)
        self.student.action_logits = parked
        self.r.teachers[2][1].action_logits = parked
        self.compare()
        self.assertEqual(self.counts["repair_compared"], 2)
        self.assertFalse(self.counts["repair_verified"])
        self.assertFalse(self.r.lessons[2, "ground"])

    def test_stop_propagates_without_adding_partial_trial(self):
        self.register()
        check = Mock(side_effect=InterruptedError())
        with self.assertRaises(InterruptedError):
            self.r.compare(self.student, Random(7), self.counts, check)
        self.assertFalse(self.counts)

    def test_coverage_before_reuse_and_per_mode_retirement(self):
        self.register()
        for seed in (7, 18, 22, 25, 32, 35, 48, 62):
            self.compare(seed)
        n = self.counts["repair_frames"]
        self.assertGreater(n, 48)
        x, y = self.r.sample(n, Random(2))
        self.assertEqual(x.shape, (n, INPUTS))
        self.assertEqual(y.shape, (n, 8))
        self.assertEqual((x.dtype, y.dtype), (np.float32, np.int64))
        self.assertEqual(len(np.unique(x, axis=0)), n)
        padded, labels = self.r.sample(n + 100, Random(2))
        self.assertEqual((labels >= 0).any(1).sum(), n)
        self.assertEqual((padded == 0).all(1).sum(), 100)
        self.student.action_logits = self.r.teachers[2][1].action_logits
        self.assertTrue((self.r.sample(n, Random(3))[1] == -1).all())
        self.r.register(3, 16, self.weights)
        self.r.register(2, 15, self.weights)
        self.assertEqual(self.r.sample(128, Random(2))[0].shape, (128, INPUTS))
        self.r.register(2, 17, self.weights)
        self.assertIsNone(self.r.sample(8, Random(2)))

    def test_ignore_irrelevant_controls_and_idle_frames(self):
        car = Car(0, 0, (0, 0, 17), (300, 100, 0), 0, 0)
        frame = Frame(0., car, (), (0, 0, 100), (0, 0, 0))
        self.assertIsNone(_target(frame, Controls(pitch=1., boost=True)))
        flight = replace(frame, me=replace(car, grounded=False), flip_available=False)
        self.assertIsNone(_target(flight, Controls(steer=1., jump=True, handbrake=True)))
        self.assertEqual(_target(flight, Controls(roll=-1.)), [1, -1, 1, 1, 0, -1, -1, -1])
        self.assertEqual(_target(frame, Controls(pitch=1., jump=True))[2], 2)


def aligned(sim, size, slot, skill, rng, level, *, approaches):
    """A car already on course can hit either high ball or land without input."""
    sim._begin(False)
    x = 3970 if skill == "wall" else 0
    z = 17 if skill == "recovery" else 550
    sim._cars[slot].set_state(_car(x, 0, z, pi / 2, 1200, 50, airborne=z > 17))
    sim._cars[1-slot].set_state(_car(1000, 4000, 17, -pi / 2, 0, 50))
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, 480, 550)))
    sim._observe()


class RetentionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.weights = Agent().state_dict()

    def setUp(self):
        self.r = Repairs(retention=True)
        self.r.register(1, 11, self.weights)
        self.student = Mock(action_logits=parked)
        self.counts = Counter()

    def test_mode_and_skill_rotation_student_wins_skip_rematches(self):
        for size in (2, 3):
            self.r.register(size, 12, self.weights)
        rng = Random(45)
        with patch("neural_skill_repair.run_skill", return_value=True) as run:
            for _ in range(24):
                self.r.compare(self.student, rng, self.counts, None)
        self.assertEqual(run.call_count, 24)
        starts = [call.args[:4] for call in run.call_args_list]
        self.assertEqual(len({seed for _, seed, _, _ in starts}), 24)
        self.assertTrue(all(seed < 2**63 and slot < size * 2 for size, seed, slot, _ in starts))
        for size in (1, 2, 3):
            self.assertEqual(Counter(skill for mode, _, _, skill in starts if mode == size),
                             {"recovery": 4, "aerial": 2, "wall": 2})
        self.assertEqual(self.counts["repair_student"], 24)
        self.assertFalse(self.counts["repair_verified"])

    def test_recent_verified_losses_focus_checks_and_rows_then_fade(self):
        for size in (2, 3):
            self.r.register(size, 12, self.weights)
        rng = Random(73)
        skills = ("recovery", "aerial", "wall")
        losing = {(2, "recovery"), (3, "recovery"), (3, "wall")}
        starts = Counter()

        def trial(size, seed, slot, skill, driver, *args, **kwargs):
            key = size, skill
            if driver.path is None:
                starts[key] += 1
                # Supply two routes everywhere, then keep losing in three cells.
                return len(self.r.lessons[key]) >= 2 and key not in losing
            x = np.zeros((24, INPUTS), np.float32)
            x[:, :2] = size, skills.index(skill)
            x[:, 2] = 24 * self.counts["repair_compared"] + np.arange(24)
            driver.path.extend((row, [2, 1, 1, 1, 1, 0, 0, 0]) for row in x)
            return True

        def checks(n):
            starts.clear()
            before = self.counts["repair_compared"]
            for _ in range(n):
                self.r.compare(self.student, rng, self.counts, None)
            self.assertEqual(self.counts["repair_compared"] - before, n)
            self.assertEqual(sum(starts.values()), n)

        def verify_rows(n):
            x, y = self.r.sample(n, rng)
            self.assertEqual(len(np.unique(x[:, 2])), n)
            self.assertTrue((y[:, 0] == 2).all())
            self.assertTrue((y[:, 1:] == -1).all())
            for batch in np.split(x, n // 8):
                self.assertEqual(Counter(batch[:, 1]), {0: 4, 1: 2, 2: 2})
            self.assertEqual(Counter((size, skills[int(i)]) for size, i in x[:, :2]), starts)

        with patch("neural_skill_repair.run_skill", trial), patch("neural_skill_repair._coasts", return_value=False):
            checks(36)
            checks(240)
            self.assertEqual(starts, {
                (1, "recovery"): 24, (2, "recovery"): 48, (3, "recovery"): 48,
                (1, "aerial"): 20, (2, "aerial"): 20, (3, "aerial"): 20,
                (1, "wall"): 15, (2, "wall"): 15, (3, "wall"): 30,
            })
            verify_rows(240)
            losing.clear()
            # Replacing only the 3s driver retires its bonus immediately.
            self.r.register(2, 12, self.weights)
            self.r.register(3, 13, self.weights)
            checks(24)
            self.assertEqual([starts[size, "wall"] for size in (1, 2, 3)], [2, 2, 2])
            self.assertEqual([starts[size, "recovery"] for size in (1, 2, 3)], [3, 6, 3])
            checks(144)
            checks(72)
            for size in (1, 2, 3):
                self.assertEqual([starts[size, skill] for skill in skills], [12, 6, 6])
            verify_rows(72)

    def test_repeats_and_passive_wins_cannot_earn_extra_turns(self):
        for size in (2, 3):
            self.r.register(size, 12, self.weights)

        def trial(size, seed, slot, skill, driver, *args, **kwargs):
            if driver.path is None:
                return size == 1
            driver.path.extend([(np.zeros(INPUTS, np.float32), [2, 1, 1, 1, 1, 0, 0, 0])] * 2)
            return True

        with patch("neural_skill_repair.run_skill", trial), patch(
                "neural_skill_repair._coasts", side_effect=lambda size, *args: size == 2):
            for _ in range(96):
                self.r.compare(self.student, Random(13), self.counts, None)
        self.assertEqual(self.counts["repair_verified"], 3)
        self.assertEqual(self.counts["repair_passive"], 32)
        for size in (1, 2, 3):
            self.assertEqual(self.counts[f"repair_{size}_recovery_compared"], 16)
            self.assertEqual(self.counts[f"repair_{size}_aerial_compared"], 8)
            self.assertEqual(self.counts[f"repair_{size}_wall_compared"], 8)

    def test_verified_uncued_controls_and_idle_counterexamples_in_rocketsim(self):
        for turn, skill, pilot in ((0, "recovery", lambda f: _recover(f.me)),
                                   (1, "aerial", aerial), (3, "wall", wall)):
            with self.subTest(skill=skill):
                # Record a successful discretized test policy. Replay its
                # outputs through the real uncued model input/history path.
                actions = []

                def record(frames, reset):
                    control = pilot(frames[0])
                    row = labels({key: getattr(control, key) for key in CHANNELS})
                    actions.append(torch.nn.functional.one_hot(torch.tensor([row]), 3))
                    return [commands(row)]

                rng = Random(1)
                slot, seed, level = rng.randrange(2), rng.getrandbits(63), rng.uniform(.1, 1.)
                style = rng.choice(("aggressive", "defensive", "control"))
                self.assertTrue(run_skill(1, seed, slot, skill, record, ScriptedTeam(style), difficulty=level))

                def compare(scores):
                    self.r.turn = turn
                    self.r.teachers[1][1].action_logits = scores
                    self.r.compare(self.student, Random(1), self.counts, None)

                compare(parked)
                bank = self.r.lessons[1, skill]
                self.assertFalse(bank)
                # Override only the passive replay to exercise a real idle
                # success. Strict scoring alone would always reject idle.
                with patch("neural_skill_repair.reset_skill", aligned):
                    compare(Mock(side_effect=actions))
                self.assertFalse(bank)
                self.assertEqual(self.counts[f"repair_1_{skill}_passive"], 1)
                compare(Mock(side_effect=actions))
                self.assertEqual(self.counts[f"repair_1_{skill}_verified"], 1)
                x, y = bank[seed]
                self.assertGreater(len(x), 2)
                for offset in (0, WIDTH):
                    self.assertFalse(x[:, offset+V4_WIDTH:offset+V5_WIDTH].any())
                if skill == "recovery":
                    self.assertTrue((y[:, [0, 1, 5, 6, 7]] == -1).all())
                    self.assertTrue((y[:, 4] != 1).any())
                elif skill == "aerial":
                    self.assertTrue((y[:, 5] == 1).any())
                    self.assertTrue((y[:, 2] == 2).any())
                else:
                    self.assertTrue((y[:, 1] == 2).any())
        self.assertEqual(self.counts["repair_compared"], 9)

    def test_scarce_skills_get_slots_without_repeating_decisions(self):
        for i, skill in enumerate(["recovery"] * 9 + ["aerial", "wall"]):
            x = np.zeros((8, INPUTS), dtype=np.float32)
            x[:, 0] = i * 8 + np.arange(8)
            x[:, 1] = {"recovery": 1, "aerial": 2, "wall": 3}[skill]
            self.r.lessons[1, skill][i] = x, np.ones((8, 8), dtype=np.int64)
        x, _ = self.r.sample(24, Random(4))
        self.assertEqual(len(np.unique(x[:, 0])), len(x))
        for batch in np.split(x, 3):
            self.assertEqual(Counter(batch[:, 1]), {1: 4, 2: 2, 3: 2})
        x, y = self.r.sample(96, Random(4))
        used = (y >= 0).any(1)
        self.assertEqual(len(np.unique(x[used, 0])), 88)
        self.assertEqual(used.sum(), 88)
