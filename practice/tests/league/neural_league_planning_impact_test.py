"""Check paired goals independently of reward shape and the observed replay score."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_fields import LIBRARY
from league_design_sim import Practice, Step
from league_planning_review import Review
from league_planning_starts import build
from league_shadow_check import evaluate_all
from match_freedom import INPUTS
from tests.league.neural_league_shadow_check_test import CPUPractice, Driver


class ImpactTests(TestCase):
    def test_pairing_and_magnitude_are_independent_of_goal_sign_and_rejected_plays(self):
        audit = Review()
        audit.train(("replayDefense",)*5)
        returns = torch.zeros(5, 8)
        returns[:, 1] = torch.tensor([-1., 1., .5, -.25, 8.])
        # Prevent a concession, concede instead of scoring, score, tie, keep
        # the driver despite an available save. No rejected goal is credited.
        goals = torch.zeros(5, 8, dtype=torch.long)
        goals[:, 0] = torch.tensor([-1, 1, 0, -1, -1])
        goals[:, 1] = torch.tensor([0, -1, 1, -1, 1])
        goals[3] = -1
        kind = ("replayDefense",)*5
        audit.assess(kind, torch.tensor([1, 1, 1, 1, 0]), returns, goals=goals)
        saved = audit.state()
        self.assertEqual(saved["replayDefense"]["training"], 5)
        self.assertEqual(saved["impact"]["replayDefense"], dict(
            origins=5, changed=4, gain=1.5, loss=1.25, driverFor=1, driverAgainst=3,
            goalsFor=1, goalsAgainst=3, prevented=1, conceded=1, created=1, lost=1, avoidable=2))
        self.assertEqual(Review(saved).state(), saved)

    def test_old_counts_do_not_inflate_new_comparisons_and_invalid_batch_is_atomic(self):
        review = Review()
        review.assess(["ground"], torch.tensor([1]), torch.arange(8.).reshape(1, 8))
        old = review.state()
        del old["impact"], old["replayDefense"], old["replayAttack"], old["replayPressure"]
        review = Review(old)
        saved = review.state()
        self.assertEqual(saved["ground"]["won"], 1)
        self.assertEqual(saved["impact"]["ground"]["origins"], 0)
        invalid = torch.zeros(2, 8, dtype=torch.long)
        invalid[1, 7] = -2
        for goals in (invalid, invalid.float(), invalid[:, :7]):
            with self.assertRaises(ValueError):
                review.assess(["defense"]*2, torch.tensor([0, 3]), torch.zeros(2, 8), goals=goals)
            self.assertEqual(review.state(), saved)
        for change in (dict(allowed=0), dict(prevented=1), dict(loss=1.), dict(avoidable=1),
                       dict(gain=float("nan")), dict(origins=2), dict(changed=1)):
            broken = deepcopy(saved)
            broken["impact"]["ground"].update(change)
            with self.assertRaises(ValueError):
                Review(broken)

    @staticmethod
    def choices(x, hidden, action):
        return torch.ones(len(x), dtype=torch.long, device=x.device), x.new_zeros(len(x), 8, 6, 8)

    def test_setup_post_terminal_and_label_tick_never_change_scores(self):
        sim = CPUPractice()
        student = SimpleNamespace(model=Driver(), bias=torch.zeros(3))
        probe = build(1, 840, "cpu", held_out=True, count=3)
        probe.prepared[0][1][:, 1:] = 0.
        info = probe.prepared[1]
        info.actors = (0, 1, 1)
        info.kinds = ("defense", "aerial", "defense")
        seen = []

        def advance(act, history, n, tick, trace):
            x = torch.zeros(n, 2, INPUTS)
            x[..., 2], x[..., 17], x[..., 19], x[..., 27] = .1, .15, -.3, 1.
            a, p, v = act(x)
            b, _, _ = act(x)
            active = torch.ones(n*2, dtype=torch.bool)
            terminal = ~active
            sim.pool[1].scoring_side.zero_()
            if tick == 4:   # Early touch in one field disqualifies the last group.
                x[16, 0, 14] = 1.
            if tick == 7:
                terminal[0] = True  # A demo ends only personal credit.
            if tick == 8:
                sim.pool[1].scoring_side[0:2] = 1.
                terminal[2] = True
            if tick == 9:
                sim.pool[1].scoring_side[1] = -1.  # Would reverse the goal after reset.
            if tick == 36:
                sim.pool[1].scoring_side[8] = 1.  # Last tick, from Orange's perspective.
                terminal[17] = True
            if tick < 7 or tick == 37:
                sim.pool[1].scoring_side.fill_(1.)
            return Step(x.flatten(0, 1), x, history, a, b, p, v, torch.ones(n*2),
                        active, active, terminal)

        sim.pool[1] = SimpleNamespace(f=SimpleNamespace(n=64), load=lambda *a: None, advance=advance,
                                      live=torch.ones(64, dtype=torch.bool), scoring_side=torch.zeros(64))
        kinds, _, rewards, goals = evaluate_all(
            sim, student, probe, 2, self.choices, with_goals=True,
            observe=lambda rows, keep, mode, seats: seen.append((len(rows), keep.tolist(), mode, seats)))
        self.assertEqual(seen, [(31, [True, True, False], 1, info.actors)])
        self.assertEqual(kinds, ["defense", "aerial"])
        self.assertEqual(goals.tolist(), [[1, 1, 0, 0, 0, 0, 0, 0], [-1, 0, 0, 0, 0, 0, 0, 0]])
        self.assertEqual(rewards.tolist(), [[1.+6., 2.]+[30.]*6, [30.]*8])
        # Recovering from a demo while already ahead earns a normal goal,
        # not another lead bonus. No other returns should change.
        probe.prepared[0][1][:, 1] = 2.
        _, _, extended, _ = evaluate_all(sim, student, probe, 2, self.choices, with_goals=True)
        rewards[0, 0] -= 1.
        torch.testing.assert_close(extended, rewards)

    @skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Requires GPU simulator")
    def test_actual_scoreboard_on_both_teams_before_reset(self):
        sim = Practice()
        self.addCleanup(sim.close)
        student = SimpleNamespace(model=Driver(), bias=torch.zeros(3, device="cuda"))
        probe = build(1, 882, "cuda", held_out=True, count=4)
        del probe.warmup
        (state, clock), info = probe.prepared
        # A ball on its way into the Orange goal. The recorded score has
        # Orange ahead by five, which should be irrelevant to this comparison.
        state[:, :9] = state.new_tensor([0., 4350., 135., 0., 1800., 0., 0., 0., 0.])
        clock[:, 1:] = clock.new_tensor([3., 8.])
        for i, side in enumerate((-1, 1)):
            state[:, 9+19*i:9+19*i+6] = state.new_tensor([3200.*side, 0., 17., 0., 0., 0.])
        info.actors = (0, 1, 0, 1)
        info.review_kinds = ("ground", "replayDefense")*2
        kinds, _, _, goals = evaluate_all(sim, student, probe, 62, self.choices, with_goals=True)
        self.assertEqual(kinds, list(info.review_kinds))
        self.assertEqual(goals.tolist(), [[1]*8, [-1]*8]*2)
