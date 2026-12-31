"""Matched exploration for replay handovers and the unchanged PPO likelihood."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch

from gpu_fields import LIBRARY
from league_branches import Branches, COPIES
import league_design_sim as sim
from league_large_lessons import LargeStudent
from league_large_play import branch_sources
from match_freedom import INPUTS, _parameters
from tests.league.neural_league_design_sim_fast_test import scenes


def group(size, actors):
    n = len(actors)
    return Branches(size, actors, tuple(range(n)), ("boost",)*n, (True,)*n)


class Joint:
    name = "large"

    def __call__(self, x, h):
        return x[:, :14], x[:, :5]

    def actions(self, hidden, buttons):
        return hidden+.4*buttons[:, :1]


class CommonDraws(TestCase):
    def test_ordinary_self_play_keeps_independent_draws_and_rng_consumption(self):
        x, bias = torch.zeros(24, INPUTS), torch.zeros(3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7109)
            buttons = torch.bernoulli(torch.full((len(x), 3), .5))
            raw = x[:, :14].clone()
            raw[:, :5] = Joint().actions(x[:, :5], buttons)
            mean, scale, _ = _parameters(raw, torch.tanh)
            axes = mean+torch.randn_like(mean)*scale.exp()
            end = torch.get_rng_state()
            torch.manual_seed(7109)
            actions, _, _ = sim.distribution(Joint(), bias, x, None)
            self.assertTrue(torch.equal(torch.get_rng_state(), end))
            torch.testing.assert_close(actions, torch.cat((axes, buttons), 1), rtol=0., atol=0.)
            self.assertEqual(len(actions.unique(dim=0)), len(actions))

    def test_each_seat_keeps_its_own_button_probabilities_analog_law_and_likelihood(self):
        x = torch.zeros(2, INPUTS)
        x[1, :10] = .6
        x[:, 10:13] = torch.tensor([[-3.], [3.]])
        bias, sources = torch.zeros(3), torch.zeros(2, dtype=torch.long)
        model = Joint()
        with patch.object(torch, "rand_like", return_value=torch.full((2, 3), .5)), \
                patch.object(torch, "randn_like", return_value=torch.tensor([[.125]*5, [-.5]*5])):
            actual, logp, _ = sim.distribution(model, bias, x, None, sources=sources)
        self.assertTrue(actual[0, 5:].eq(0).all() and actual[1, 5:].eq(1).all())
        raw = x[:, :14].clone()
        raw[:, :5] = model.actions(x[:, :5], actual[:, 5:])
        mean, scale, _ = _parameters(raw, torch.tanh)
        torch.testing.assert_close(actual[:, :5], mean+.125*scale.exp())
        rng = torch.get_rng_state()
        _, repeated, _ = sim.distribution(model, bias, x, None, actual)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        torch.testing.assert_close(repeated, logp, rtol=0., atol=0.)

    def test_one_second_intervention_at_both_control_ticks_then_matched_followup(self):
        student = SimpleNamespace(model=Joint(), bias=torch.zeros(3))
        for size in (1, 2, 3):
            cars, fields = 2*size, 2*COPIES
            actors = (0, cars-1)
            sources = branch_sources(group(size, actors), "cpu")
            # Constant conditions make differences due to sampling observable.
            x = torch.zeros(fields, cars, INPUTS)
            batch = SimpleNamespace(x=x, live=torch.ones(fields, dtype=torch.bool),
                                    load=Mock(), sampler=Mock(return_value=None))

            def advance(act, h, *args):
                a, main, v = act(x)
                b, mid, _ = act(x)
                alive = torch.ones_like(v, dtype=torch.bool)
                return sim.Step(x.flatten(0, 1), x.flatten(0, 1), h, a.flatten(0, 1),
                                b.flatten(0, 1), main+mid, v, torch.zeros_like(v), alive, alive, ~alive)

            batch.advance = advance
            sim_driver = sim.Practice()
            sim_driver._batch = Mock(return_value=batch)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(541)
                turns, _ = sim_driver._play({"large": student}, size, (x[:, 0], x[:, 0, :3]), 0,
                                            sim.EXPLORE_TICKS+2, None, sources=sources)
            for t, turn in enumerate(turns):
                self.assertFalse(torch.equal(turn.a, turn.b))
                for action in (turn.a, turn.b):
                    scene = action.view(2, COPIES, cars, 8)
                    self.assertFalse(torch.equal(scene[0], scene[1]))
                    for i, actor in enumerate(actors):
                        for seat in range(cars):
                            count = len(scene[i, :, seat].unique(dim=0))
                            self.assertEqual(count, COPIES if t < sim.EXPLORE_TICKS and actor == seat else 1)

    def test_invalid_focal_seat_is_rejected_before_sampling(self):
        for seats in ((), (2,), (-1,)):
            with self.assertRaises(ValueError):
                branch_sources(group(1, seats), "cpu")


@skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
class CapturedAlternatives(TestCase):
    @torch.no_grad()
    def test_eager_and_captured_sampling_agree_across_role_and_map_changes(self):
        torch.manual_seed(182)
        slow, fast = sim.Practice(graphs=False), sim.Practice()
        self.addCleanup(slow.close)
        self.addCleanup(fast.close)
        students = {"large": LargeStudent("cuda")}
        for groups in (16, 3):
            initial = tuple(t.repeat_interleave(COPIES, 0) for t in scenes(2, groups, 46))
            for actor in (0, 3):
                sources = branch_sources(group(2, (actor,)*groups), "cuda")
                args = students, 2, initial, 119, sim.EXPLORE_TICKS+2
                previous = torch.zeros(len(initial[0]), 4, 8, device="cuda")
                previous[:, actor, 6] = 1.
                rng = torch.cuda.get_rng_state()
                a, left = slow.play(*args, sources=sources, previous=previous)
                end = torch.cuda.get_rng_state()
                torch.cuda.set_rng_state(rng)
                b, right = fast.play(*args, sources=sources, previous=previous)
                self.assertTrue(torch.equal(end, torch.cuda.get_rng_state()))
                torch.testing.assert_close(b[0].x[:, -17:-9], previous.flatten(0, 1))
                graph = fast.pool[2].action_graph if groups == 16 else fast.tails[groups*COPIES*4]
                torch.testing.assert_close(graph.sources, sources[1])
                first = b[0].a.view(groups, COPIES, 4, 8)[0]
                for seat in range(4):
                    self.assertEqual(len(first[:, seat].unique(dim=0)), COPIES if seat == actor else 1)
                for expected, actual in zip(a, b, strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
                torch.testing.assert_close(left["large"][1], right["large"][1], rtol=0., atol=0.)
