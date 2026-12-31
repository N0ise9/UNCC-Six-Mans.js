"""Matched outcome checks, replay-only boundaries and the real driver update."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from league_large_lessons import LargeStudent
from league_learning import Learning
from league_memory import SHAPE
from league_play_lessons import PlayLessons, outcomes
from league_rewards import KEYS
from league_shadow import proposals
from league_shadow_check import train_pairs
from league_world import World
from match_freedom import INPUTS
from tests.league.neural_league_retention_test import game


def example():
    # One blue and one orange decision, each with three alternate executions.
    ids = torch.arange(8).view(2, 4)*4+torch.tensor([[0], [3]])
    z = torch.zeros(32, INPUTS)
    z[:, 10:12] = 1.
    samples = []
    for i in range(4):
        x = z.clone()
        x[:, 0] = torch.arange(32)
        x[:, 1] = i
        mid = x.clone()
        mid[:, 1] += .5
        samples.append(SimpleNamespace(x=x, mid=mid, past=torch.full((32, *SHAPE), float(i)),
                                       refined=torch.ones(32, dtype=torch.bool)))
    data = dict(credits=torch.zeros(3, 8, 4, len(KEYS)), ids=ids, rows=samples,
                keep=torch.tensor([True, True]), valid=torch.ones(3, 2, 4, dtype=torch.bool),
                scored=torch.zeros(3, 2, 4, dtype=torch.bool), goals=torch.zeros(2, 4, dtype=torch.long))
    data["credits"][2, 2, 0, KEYS.index("shot")] = .15
    data["credits"][2, 7, 3, KEYS.index("save")] = .3
    moves = torch.zeros(2, 3, 6, 8)
    moves[0, 1, :, 1] = -.6
    moves[1, 2, :, 1] = .8
    returns = torch.tensor([[0., .03, .15, 0.], [0., .08, .04, .3]])
    return data, (None, None, None, moves, returns)


class LessonTests(TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(1337)
        self.train = SimpleNamespace(held_out=False)

    def test_rival_spoiling_an_attempt_never_gifts_a_bonus_or_erases_an_independent_pass(self):
        data, pairs = example()
        c = data["credits"].zero_()
        # Opposite colors with the same three outcomes. A rival spoils an
        # existing shot, cancels a teammate's shot, or also completed a pass.
        for offset, rival in ((0, 2), (4, 0)):
            c[1, offset+1:offset+4, rival, KEYS.index("shot")] = -.15
            c[0, offset+2, rival+1, KEYS.index("shot")] = .15
            c[0, offset+3, rival, KEYS.index("pass")] = .08
        score, winners, _ = outcomes(data, pairs[-1])
        expected = pairs[-1].clone()
        expected[:, 3] -= .08
        torch.testing.assert_close(score, expected)
        self.assertFalse(winners.any())

    def test_spoiling_a_shot_cannot_teach_an_otherwise_positive_sequence(self):
        data, pairs = example()
        c = data["credits"]
        # A shot followed by spoiling it and a later team goal. On the
        # other side, a save after spoiling a shot beats the reference.
        c[0, 2, 0, KEYS.index("shot")] = .15
        c[0, 2, 0, KEYS.index("touch")] = .03
        c[1, 2, 0, KEYS.index("shot")] = -.15
        c[2, 2, 0, KEYS.index("shot")] = 0.
        c[0, 7, 3, KEYS.index("shot")] = -.15
        data["goals"][0, 2] = 1
        data["scored"][-1, 0, 2] = True
        queue = PlayLessons()
        score = queue.collect(self.train, data, pairs)[-1]
        torch.testing.assert_close(score, pairs[-1])
        self.assertFalse(any(queue.banks.values()))
        # A debit after the recorded goal belongs to the next match.
        data["scored"][1, 0, 2] = True
        data["scored"][-1, 0, 2] = False
        c[1, 2, 0, KEYS.index("shot")] = 0.
        c[-1, 2, 0, KEYS.index("shot")] = -.15
        self.assertEqual(outcomes(data, pairs[-1])[1].tolist(), [2, 0])

    def test_only_better_executed_contributions_and_eligible_groups(self):
        data, pairs = example()
        score, winners, _ = outcomes(data, pairs[-1])
        self.assertEqual(winners.tolist(), [2, 3])
        self.assertAlmostEqual(float(score[0, 2]), .30, places=5)
        data["keep"][0] = False
        self.assertEqual(outcomes(data, pairs[-1][1:])[1].tolist(), [3])
        # No teaching from a teammate's shot, unresolved threats, a demo
        # that cut the intervention short, or an opportunity already earned.
        for cause in ("teammate", "danger", "demo", "no_gain", "already", "counter", "interrupted"):
            data, pairs = example()
            if cause == "teammate":
                data["credits"] = data["credits"].roll(1, dims=2)
            if cause == "danger":
                data["rows"][-1].x[:, 27] = 1.
            if cause == "demo":
                data["valid"][-1] = False
            if cause == "no_gain":
                pairs[-1][:, 0] = .8
            if cause == "already":
                data["credits"][:, 0] = data["credits"][:, 2]
                data["credits"][:, 4] = data["credits"][:, 7]
            if cause == "counter":
                data["goals"][:, 1:] = -1
            if cause == "interrupted":
                data["rows"][2].refined.zero_()
            self.assertEqual(outcomes(data, pairs[-1])[1].tolist(), [0, 0], cause)

    def test_match_credits_keep_correct_color_and_never_relabel_losing_shots(self):
        data, pairs = example()
        data["credits"][0, 7, 0, KEYS.index("shot")] = .15
        data["credits"][1, 4, 3, KEYS.index("pass")] = .04
        data["goals"][0, 0] = 1
        score, winners, _ = outcomes(data, pairs[-1])
        self.assertEqual(winners.tolist(), [0, 3])
        self.assertAlmostEqual(score[1, 3].item(), .15, places=5)
        self.assertAlmostEqual(score[1, 0].item(), .04, places=5)

    def test_prevented_shot_requires_a_measured_safe_clearance(self):
        data, pairs = example()
        data["credits"].zero_()
        data["credits"][0, 2, 0, KEYS.index("touch")] = .03
        data["rows"][0].x[:, 1] = -.6
        data["rows"][-1].x[:, 1] = -.57
        data["goals"][0, 0] = -1
        self.assertFalse(outcomes(data, pairs[-1])[1].any())
        data["rows"][-1].x[:, 1] = -.4
        self.assertEqual(outcomes(data, pairs[-1])[1].tolist(), [2, 0])
        data["rows"][-1].x[:, 19] = -.1
        self.assertFalse(outcomes(data, pairs[-1])[1].any())
        data["rows"][-1].x[:, 19] = .1
        data["goals"][0, 0] = 0
        self.assertFalse(outcomes(data, pairs[-1])[1].any())

    def test_split_and_causal_observations_at_each_control_tick(self):
        data, pairs = example()
        queue = PlayLessons()
        for held_out in (True, None):
            probe = SimpleNamespace(held_out=held_out)
            with self.assertRaises(ValueError):
                queue.collect(probe, data, pairs)
            with self.assertRaises(ValueError):
                train_pairs(None, None, probe, 313, None, lessons=True, capture={})
        queue.collect(self.train, data, pairs)
        for name, seat, steer in (("attack", 8, -.6), ("defense", 31, .8)):
            x, past, y, _ = queue.banks[name][0]
            self.assertTrue((x[:, 0] == seat).all())
            torch.testing.assert_close(x[:, 1], torch.arange(6)/2.)
            self.assertEqual(past[:, 0, 0].tolist(), [0., 1., 2.])
            self.assertTrue((y[:, 1] == steer).all())
        self.assertIsNone(queue.loss(None))

    def test_successes_reach_driver_with_bounded_reuse_and_no_ppo_or_validation(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        learning = Learning(root, root, "control")
        student = LargeStudent("cpu")
        world = World("cpu")
        for i in range(1, 10):
            learning.retention.observe(game(i), 2, "ssl", i)
        baseline = deepcopy(student)
        alternate = deepcopy(learning)
        generated = SimpleNamespace(held_out=False, warmup=True)
        for _ in range(5):
            world.lessons.collect(generated, *example())
        self.assertIsNone(world.lessons.loss(student))
        for _ in range(2):
            world.lessons.collect(self.train, *example())
        learning.rehearse(student, 9, 50_000_000, world=world)
        alternate.rehearse(baseline, 9, 50_000_000)
        self.assertFalse(torch.equal(student.model.actor.weight, baseline.model.actor.weight))
        self.assertFalse(student.ppo.state)
        self.assertFalse(student.validation.rows)
        self.assertEqual(world.lessons.counts["updates"], 1)
        self.assertEqual(world.lessons.counts["uses"], 6)
        for _ in range(3):
            self.assertEqual(world.lessons.loss(student)[1], 6)
        self.assertIsNone(world.lessons.loss(student))
        saved = world.state()
        self.assertEqual(World("cpu", saved).report(), world.report())
        del saved["lessons"]
        saved["shadow"].update(origins=35, changed=7, lost=7)
        saved["review"]["ground"].update(training=782)
        migrated = World("cpu", saved)
        self.assertEqual(migrated.shadow["origins"], 0)
        self.assertEqual(migrated.prior_review["shadow"]["lost"], 7)
        self.assertEqual(migrated.prior_review["review"]["ground"]["training"], 782)
        again = World("cpu", migrated.state())
        self.assertEqual(migrated.prior_review, again.prior_review)

    def test_aims_behind_ball_and_offers_directional_dodge_or_wide_clear(self):
        x = np.zeros((3, INPUTS), np.float32)
        x[:, 7] = x[:, 10] = x[:, 11] = 1.
        x[:, 21:25] = [.2/3., 1300/4100., 3800/5200., 95/2050.]
        x[:, :2] = (1300/4100., 3150/5200.)
        x[1, [0, 22]] *= -1
        x[2, 27] = 1.
        names, controls = proposals(x, np.zeros((3, 8), np.float32))
        self.assertEqual(names[:, 7].tolist(), ["shoot", "shoot", "clear"])
        self.assertGreater(controls[0, 7, 0, 1]*controls[2, 7, 0, 1]*-1, 0.)
        self.assertAlmostEqual(controls[0, 7, 0, 1], -controls[1, 7, 0, 1])
        self.assertEqual(names[0, 5], "strike")
        self.assertEqual(controls[0, 5, :, 5].tolist(), [1, 1, 0, 0, 1, 0])
        self.assertLess(controls[0, 5, 4, 2], -.9)
        planner = World("cpu").planner
        for offset in range(7):
            planner.updates = offset
            batch = planner.propose(torch.from_numpy(x), torch.zeros(3, 512), torch.zeros(3, 8))
            for choices, reference in zip(batch.numpy(), controls):
                self.assertEqual(len(np.unique(choices, axis=0)), 3)
                self.assertTrue(any(np.array_equal(option, reference[index])
                                    for index in (5, 7) for option in choices))
