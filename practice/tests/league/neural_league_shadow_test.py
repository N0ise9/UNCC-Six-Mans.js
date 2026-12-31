"""The observer ranks causal controls, never a later recorded action."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np
import torch

from league_brain import DesignTrace, Trace
from league_large import Policy
from league_large_lessons import LargeStudent
from league_large_play import Handover, LeaguePractice
from league_memory import SHAPE
from league_shadow import frames, proposals, select, predictor
from league_world import World
from match_freedom import INPUTS, PRESSES
from tests.league.neural_league_branches_test import source, populate


def identical(seq):
    shape = (*seq.shape[:2], 3)
    return np.zeros((*shape, 13), np.float32), np.zeros((*shape, 4), np.float32)


class Shadow(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(736)
        self.x = np.zeros((4, INPUTS), np.float32)
        self.x[:, 7] = 1.
        self.x[:2, 11] = 1.
        self.x[::2, 10] = .5
        self.x[2:, 12] = 1.
        self.x[1::2, -12] = 1.
        self.actions = np.zeros((4, 8), np.float32)

    def test_legal_distinct_options_and_no_hidden_future(self):
        self.actions[0, 0] = 1.
        before = self.actions.copy()
        names, seq = proposals(self.x, self.actions)
        self.assertEqual(seq.shape, (4, 8, 6, 8))
        np.testing.assert_equal(self.actions, before)
        np.testing.assert_equal(seq[:, 0], np.repeat(before[:, None], 6, axis=1))
        for choices in seq:
            self.assertEqual(len(np.unique(choices, axis=0)), 8)
        self.assertTrue((np.abs(seq) <= 1.).all())
        self.assertTrue(np.isin(seq[..., 5:], [0., 1.]).all())
        self.assertEqual(names[0, 5], "jump")
        self.assertEqual(names[2, 7], "dodge")
        self.assertTrue((seq[2, 7, :, 5] == [1, 1, 0, 0, 0, 0]).all())
        self.assertFalse(seq[1::2, :, :, 5:7].any())
        self.assertFalse(seq[2:, :, :, 7].any())
        self.assertFalse(seq[:2, :, :, 2:5].any())

    def test_team_relative_goals_and_world_coordinates(self):
        def shots(seq):
            motion, logits = identical(seq)
            motion[:, 1, :, 8] = 5120./6000.
            motion[:, 2, :, 8] = -5120./6000.
            motion[:, 1, :, 0] = .5
            logits[:, 2, 1, 1] = 10.  # Self touch cannot redeem an own goal.
            logits[:, 3, 1, 2] = 10.
            return motion, logits

        for side in (0, 1):
            row = frames(self.x, self.actions, side, 512, shots)[0]
            self.assertEqual(row["choice"], 1)
            options = row["options"]
            self.assertEqual(options[0]["score"], 0.)
            self.assertLess(options[2]["score"], 0.)
            self.assertGreater(options[3]["score"], 0.)
            self.assertGreater(options[3]["touch"][2], .99)
            self.assertEqual(options[1]["ball"][-1], [0, (1-2*side)*5120, 0])
            self.assertEqual(options[1]["car"][0], [(1-2*side)*1150, 0, 0])
        self.x[:, :3] = [.5, .5, .2]
        self.x[:, 15:18] = [-.25, .125, .1]
        tied = frames(self.x, self.actions, 1, 83, identical)[0]
        self.assertEqual(tied["choice"], 0)
        self.assertEqual(tied["options"][0]["ball"][0], [0, -3900, 615])
        self.assertEqual(tied["options"][0]["car"][2], [-2050, -2600, 410])
        self.actions[0, 0] = np.nan
        with self.assertRaises(ValueError):
            frames(self.x, self.actions, 0, 83, identical)

    def test_checkpoint_and_count_boundaries(self):
        world = World("cpu")
        old = world.state()
        del old["shadow"]
        before = World("cpu", old)
        self.assertEqual(before.shadow["origins"], 0)
        result = dict(origins=9, changed=6, won=3, lost=1, tied=2)
        before.record_shadow(result)
        after = World("cpu", before.state())
        self.assertEqual(after.report()["shadow"], dict(result, version=1))
        with self.assertRaises(ValueError):
            after.record_shadow(dict(result, changed=8))
        after.record_shadow(result)
        self.assertEqual(after.shadow["origins"], 18)
        self.assertEqual(before.shadow["origins"], 9)

    @torch.no_grad()
    def test_trace_and_verifier_agree_and_observation_is_optional(self):
        student = SimpleNamespace(model=Policy().eval(), bias=torch.as_tensor(PRESSES))
        view = DesignTrace(Trace(None, 99, 123), "large", 0, 1, 1)
        state = SimpleNamespace(ball=torch.zeros(1, 9), cars=torch.zeros(1, 2, 19),
                                scores=torch.zeros(1, 2), events=torch.zeros(1, 2, 7))
        self.actions[1, 1] = .714
        row = SimpleNamespace(x=torch.from_numpy(self.x[:2]), past=torch.zeros(2, *SHAPE),
                              a=torch.from_numpy(self.actions[:2]), earned=torch.zeros(2),
                              value=torch.zeros(2), terminal=torch.tensor([False, True]))
        view.before(state, torch.zeros(1, 3))
        view.after(state, SimpleNamespace(credits=torch.zeros(1, 2, 8)), row.a[None])
        base = view.packet(student, [row])["frames"][0]
        view.world = world = World("cpu")
        world.counts["updates"] = 81
        before = torch.get_rng_state()
        sample = view.packet(student, [row])
        self.assertEqual(sample["shadowAudit"], world.shadow)
        decision = sample["frames"][0]
        shadow = decision.pop("shadow")
        self.assertEqual(decision, base)
        self.assertAlmostEqual(shadow["options"][0]["action"][1], .714)
        hidden = student.model(row.x, row.past)[1]
        chosen, prefix = select(world, row.x, hidden, row.a)
        self.assertEqual(chosen[1].item(), shadow["choice"])
        np.testing.assert_allclose(prefix[1, 0], shadow["options"][shadow["choice"]]["action"], atol=1e-5)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        world.models[0].time.fill_(torch.nan)
        self.assertEqual(view.packet(student, [row])["frames"][0], base)
        with self.assertRaises(ValueError):
            frames(self.x[:2], self.actions[:2], 1, 81, predictor(world, row.x, hidden))

    @skipUnless(torch.cuda.is_available(), "Requires GPU simulator")
    def test_integrated_physics_comparison_does_not_train(self):
        student, world = LargeStudent("cuda"), World("cuda")
        world.counts["updates"] = 84
        world.planner.forecast_updates = world.planner.updates = 64
        world.planner.groups = 512
        sim = LeaguePractice()
        self.addCleanup(sim.close)
        data, cars = source(2)
        populate(cars, "air")
        probe = Handover(data, 465, student.bias.device, "alternatives", None)
        probe.collect(torch.zeros(4*len(data), *SHAPE, device="cuda"),
                      torch.zeros(4*len(data), INPUTS, device="cuda"), 0)
        rng = torch.cuda.get_rng_state()
        sim.validate_world(student, probe, world, 17821)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertGreater(world.shadow["origins"], 0)
        self.assertEqual(world.shadow["origins"], len(probe.prepared[1].actors))
        self.assertFalse(student.ppo.state)
        self.assertFalse(world.optimizer.state)
        self.assertEqual(world.counts["updates"], 84)
