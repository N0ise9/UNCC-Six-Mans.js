"""Planner expansion, from frozen inputs to independent measured outcomes."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_fields import LIBRARY
from league_design_sim import Step
from league_large_lessons import LargeStudent
from league_large_play import LeaguePractice
from league_planning_starts import build
from league_shadow_check import evaluate_all, train_pairs
from league_world import World
from match_freedom import INPUTS
from tests.league.neural_league_shadow_check_test import CPUPractice, Driver


class AllOptions(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(4432)
        self.student = SimpleNamespace(model=Driver(), bias=torch.tensor([.25, 0., -.5]))

    def test_rejected_controls_are_run_from_identical_origins_in_bounded_batches(self):
        sim = CPUPractice()
        probe = build(2, 101, "cpu", held_out=True, count=13)
        del probe.warmup  # Exercise the normal grounded replay path.
        (state, _), info = probe.prepared
        calls, loads = [], []

        def load(reset, clock, seed, commands, history):
            self.assertLessEqual(len(reset), 64)
            loads.append(reset)

        def advance(act, history, n, tick, trace):
            x = torch.zeros(n, 4, INPUTS)
            x[..., 1] = tick/100.
            a, p, v = act(x)
            b, _, _ = act(x)
            # A different gain for each rejected control, including when
            # the recommendation is to stay. The driver reacts every tick.
            scores = a[..., 0]+b[..., 0]
            active = torch.ones(4*n, dtype=torch.bool)
            return Step(x.flatten(0, 1), x, history, a, b, p, v, scores.flatten(),
                        active, active, ~active)

        sim.pool[2] = SimpleNamespace(f=SimpleNamespace(n=64), load=load, advance=advance,
                                      live=torch.ones(64, dtype=torch.bool))

        def choices(x, hidden, action):
            calls.append(len(x))
            self.assertFalse(x[:, 1].any())
            seq = torch.zeros(len(x), 8, 6, 8)
            seq[..., 0] = torch.arange(8)[None, :, None]*.1
            return torch.arange(len(x)) % 8, seq

        kinds, picks, totals = evaluate_all(sim, self.student, probe, 84, choices)
        self.assertEqual(calls, [8, 5])
        torch.testing.assert_close(torch.cat(loads), state[::4].repeat_interleave(8, 0))
        self.assertEqual(kinds, ["ground"]*13)
        self.assertEqual(picks.tolist(), [*range(8), *range(5)])
        expected = 54.+.6*torch.arange(8)
        expected[0] = 60.
        torch.testing.assert_close(totals, expected[None].expand(13, -1))

    def test_no_reward_or_labels_if_setup_failed_and_no_split_leak(self):
        sim = CPUPractice()
        probe = build(1, 27, "cpu", held_out=False)
        info = probe.prepared[1]
        ids = torch.arange(32)*2+torch.tensor(info.actors).repeat_interleave(4)
        calls = []

        def advance(act, history, n, tick, trace):
            x = torch.zeros(n*2, INPUTS)
            x[:, 2] = .1
            x[:, 17] = .15
            x[:, 19] = -.3
            x[:, 27] = 1.
            if tick == 7:
                x[ids[0], 11] = 1.   # One twin is grounded or has no threat.
                x[ids[0], 27] = 0.
                x[ids[4], 17] = -.09
                x[ids[4], 19] = .1
            if tick == 3:
                x[ids[8], 14] = 1.   # One twin touched early.
            x = x.view(n, 2, INPUTS)
            a, p, v = act(x)
            b, _, _ = act(x)
            if tick < 7:
                for k, u in enumerate((a, b)):
                    torch.testing.assert_close(u.flatten(0, 1)[ids],
                                               probe.warmup[:, 2*tick+k].repeat_interleave(4, 0))
            active = torch.ones(2*n, dtype=torch.bool)
            terminal = ~active
            terminal[ids[12]] = tick == 4
            credit = torch.full((2*n,), 100. if tick < 7 or tick >= 37 else 1.)
            return Step(x.flatten(0, 1), x, history, a, b, p, v, credit, active, active, terminal)

        sim.pool[1] = SimpleNamespace(f=SimpleNamespace(n=64), load=lambda *a: None, advance=advance,
                                      live=torch.ones(64, dtype=torch.bool))

        def propose(x, hidden, action):
            calls.append(len(x))
            return torch.zeros(len(x), 3, 6, 8)

        capture = {}
        *_, result = train_pairs(sim, self.student, probe, 65, propose, capture=capture)
        self.assertEqual(calls, [8])
        self.assertEqual(len(capture["rows"]), 31)
        self.assertEqual(capture["keep"].tolist(), [False]*4+[True]*4)
        torch.testing.assert_close(result, torch.full((4, 4), 30.))
        with self.assertRaises(ValueError):
            evaluate_all(sim, self.student, probe, 65, propose)
        with self.assertRaises(ValueError):
            train_pairs(sim, self.student, build(1, 27, "cpu", held_out=True), 65, propose)

    def test_restore_pre_expansion_and_detailed_counts(self):
        original = World("cpu").state()
        original.pop("review")
        original["shadow"].update(origins=11, changed=9, won=5, lost=2, tied=2)
        w = World("cpu", original)
        w.review.train(("aerial", "defense"))
        choices = torch.tensor([0, 4])
        results = torch.zeros(2, 8)
        results[0, 2], results[1, 4] = 2., -1.
        w.record_shadow(w.review.assess(("aerial", "defense"), choices, results))
        restored = World("cpu", w.state())
        self.assertEqual(restored.report(), w.report())
        self.assertEqual(restored.shadow["origins"], 13)
        self.assertEqual(restored.shadow["won"], 5)
        self.assertEqual(restored.shadow["lost"], 3)
        self.assertEqual(restored.report()["review"]["aerial"]["missed"], 1)
        self.assertEqual(restored.report()["review"]["defense"]["better"], 6)

    @skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Requires GPU simulator")
    def test_real_aerial_and_defensive_decisions_and_independent_audit(self):
        student, world = LargeStudent("cuda"), World("cuda")
        sim = LeaguePractice()
        self.addCleanup(sim.close)
        world.planner.updates, world.planner.groups = 100, 1000
        world.pending = sentinel = object()
        before = student.model.input.weight.detach().clone()
        rng = torch.cuda.get_rng_state()
        for mode in (1, 2, 3):
            last = world.review.state()
            sim.train_scenarios(student, world, mode, 12831+mode)
            training = world.report()["review"]
            for kind in ("aerial", "defense"):
                self.assertGreater(training[kind]["training"], last[kind]["training"])
                self.assertEqual(training[kind]["origins"], last[kind]["origins"])
            prior = world.planner.state()
            steps = world.counts.copy()
            sim.check_scenarios(student, world, mode-1)
            checked = world.review.state()
            for kind in ("aerial", "defense"):
                self.assertGreater(checked[kind]["origins"], last[kind]["origins"])
                self.assertEqual(checked[kind]["training"], training[kind]["training"])
            self.assertEqual(world.counts, steps)
            self.assertEqual(world.planner.groups, prior["groups"])
            self.assertEqual(world.planner.updates, prior["updates"])
        self.assertEqual(world.review.state()["ground"]["origins"], 0)
        self.assertEqual(world.counts["updates"], 3)
        self.assertIs(world.pending, sentinel)
        self.assertFalse(student.ppo.state)
        self.assertTrue(torch.equal(before, student.model.input.weight))
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
