"""Verify matched interventions, causal attribution and real policy updates."""
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_fields import LIBRARY
from league_design_sim import Step
from league_large_lessons import LargeStudent
from league_large_play import LeaguePractice, branch_sources
from league_rewards import KEYS
from league_skill_practice import measure, practice, TICKS
from league_world import World


class Attempts:
    """One situation, four copies. The player defends negative local Y."""
    def __init__(self, kind, mode=1, seat=0):
        self.info = SimpleNamespace(mode=mode, actors=(seat,), kinds=(kind,), held_out=False)
        self.actor = seat
        self.seats = [i*2*mode+seat for i in range(4)]
        self.n = 8*mode
        self.x = torch.zeros(TICKS+1, self.n, 28)
        self.x[..., 7] = 1.
        self.x[..., 10:12] = 1.
        self.x[..., 16] = .12
        self.scores = torch.zeros(TICKS, 4)
        self.credits = torch.zeros(TICKS, 4, mode*2, len(KEYS))
        self.touches = torch.zeros(TICKS, 4, mode*2, dtype=torch.bool)
        self.a = torch.zeros(TICKS, self.n, 8)
        self.b = torch.zeros_like(self.a)
        self.done = torch.zeros(TICKS, self.n, dtype=torch.bool)
        self.refine = torch.ones_like(self.done)

    def pay(self, copy, step, key, value):
        self.credits[step, copy, self.actor, KEYS.index(key)] = value

    def save(self, copy, depth):
        seat = self.seats[copy]
        self.touches[10, copy, self.actor] = True
        self.x[:11, seat, 27] = 1.
        self.x[:11, seat, 19] = -2000/6000
        self.x[:, seat, 16] = depth/10400.
        self.x[12:, seat, 16] += 550./10400
        self.pay(copy, 15, "save", .3)

    def forward(self, copy):
        self.touches[20, copy, self.actor] = True
        self.pay(copy, 20, "touch", .03)
        self.x[24:, self.seats[copy], 16] += .03

    def score(self):
        z = torch.zeros(self.n)
        rows = [Step(self.x[t], self.x[t], z[:, None, None], self.a[t], self.b[t], z, z, z,
                     torch.ones_like(z, dtype=torch.bool), self.refine[t], self.done[t])
                for t in range(TICKS)]
        result, exits, focal, ids, bonus = measure(
            self.info, rows, list(self.scores), list(self.credits),
            dict(touches=self.touches, end=self.x[-1]))
        assert self.seats == ids.tolist()
        return result[self.info.kinds[0]], exits, bonus.view(TICKS, 4), focal


class Outcomes(TestCase):
    def test_orange_control_emergency_rebound_miss_and_credit_stops_at_interception(self):
        r = Attempts("defense", 3, 5)
        r.save(0, -4000.)
        r.save(1, -4900.)
        r.save(2, -4000.)
        r.scores[39, 2:] = 1.
        # A blocked shot may pay the original shooter on confirmation.
        r.credits[15, 0, 0, KEYS.index("shot")] = .15
        hits, defense, bonus, _ = r.score()
        self.assertEqual(hits, (4, 1))
        self.assertEqual(defense, dict(controlled=1, emergency=1, rebound=1, miss=1))
        self.assertTrue((bonus[:11, 0] > 0.).all())
        self.assertTrue((bonus <= .06).all())
        self.assertFalse(bonus[11:].any())
        self.assertFalse(bonus[:, 1:].any())

    def test_teammate_clearance_late_danger_and_respawn_are_not_controlled_saves(self):
        r = Attempts("defense", 2, 1)
        for copy in range(4):
            r.save(copy, -3700.)
        r.touches[11, 0, 0] = True
        r.x[-1, r.seats[1], 27] = 1.
        r.done[3, r.seats[2]] = True
        r.touches[10, 3, 1] = False
        r.touches[10, 3, 0] = True
        hits, defense, bonus, focal = r.score()
        self.assertEqual(hits, (4, 0))
        self.assertEqual(defense, dict(controlled=0, emergency=1, rebound=1, miss=2))
        self.assertFalse(bonus.any())
        self.assertTrue(focal[3].active[2])
        self.assertFalse(focal[4].active[2])

    def test_boost_requires_spending_accelerating_and_beating_rival_to_a_useful_touch(self):
        r = Attempts("boost")
        for i, seat in enumerate(r.seats):
            r.forward(i)
            r.a[:3, seat, 6] = 1.
            if i != 1:
                r.x[1, seat, 10] = .98
                r.x[2:, seat, 10] = .96
            if i != 2:
                r.x[4:, seat, 4] = .45
        r.touches[12, 3, 1] = True
        hits, _, bonus, _ = r.score()
        self.assertEqual(hits, (4, 1))
        self.assertTrue(bonus[0, 0] > 0.)
        self.assertFalse(bonus[15:].any())
        r.touches[12, 3, 1] = False
        self.assertFalse(r.score()[2].any())  # tied with equally effective unboosted approaches
        r.touches[21, 0, 1] = True
        r.scores[34, 3] = -1
        self.assertEqual(r.score()[0], (4, 0))

    def test_powerslide_needs_real_lateral_motion_alignment_and_follow_through(self):
        r = Attempts("powerslide")
        for i, seat in enumerate(r.seats):
            r.forward(i)
            r.b[3, seat, 7] = 1.
            r.x[3, seat, 4] = .45
            if i != 1:
                r.x[:5, seat, 6:8] = torch.tensor([1., 0.])
        r.refine[3, r.seats[2]] = False
        r.x[5:, r.seats[3], 6:8] = torch.tensor([1., 0.])
        self.assertEqual(r.score()[0], (4, 1))
        r.x[24:, r.seats[0], 16] = .12
        self.assertEqual(r.score()[0], (4, 0))

    def test_recovery_can_win_back_a_loose_ball_but_no_credit_for_immediate_turnover(self):
        r = Attempts("recovery")
        r.forward(0)
        r.touches[8, 0, 1] = True
        self.assertEqual(r.score()[0], (4, 1))
        r.pay(0, 27, "possession", -.001)
        self.assertEqual(r.score()[0], (4, 0))

    def test_unrelated_later_moves_cannot_complete_an_earlier_attempt(self):
        r = Attempts("powerslide")
        r.a[1, 0, 7] = 1.
        r.x[1, 0, 4] = .45
        r.x[:6, 0, 6:8] = torch.tensor([1., 0.])
        r.x[4, 0, 11] = 0.
        r.forward(0)
        self.assertEqual(r.score()[0], (4, 0))  # changed direction while airborne
        r.info.kinds = ("boost",)
        r.a[:2, 0, 6] = 1.
        r.x[1, 0, 10] = .98
        r.x[2:, 0, 10] = .96
        r.x[1, 0, 4] = 0.
        r.x[14:, 0, 4] = .6
        self.assertEqual(r.score()[0], (4, 0))  # late acceleration
        r.info.kinds = ("aerial",)
        r.x[20, 0, [2, 11]] = torch.tensor([.18, 0.])
        r.touches[22, 0, 0] = True
        r.pay(0, 24, "shot", .15)
        self.assertEqual(r.score()[0], (4, 0))  # later ground shot

    def test_aerial_requires_actual_high_contact_and_attack_needs_own_success(self):
        r = Attempts("aerial")
        r.forward(0)
        r.forward(1)
        r.x[20, r.seats[0], [2, 11]] = torch.tensor([.15, 0.])
        self.assertEqual(r.score()[0], (4, 1))
        r.info.kinds = ("attack",)
        r.pay(0, 22, "shot", .15)
        r.scores[30, 0] = -1.
        r.scores[30, 1] = 1.
        r.pay(1, 35, "shot", .15)
        self.assertEqual(r.score()[0], (4, 0))
        r.pay(1, 23, "pass", .08)
        self.assertEqual(r.score()[0], (4, 1))
        r.info.held_out = True
        with self.assertRaises(ValueError):
            r.score()

    @skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Requires GPU simulator")
    def test_updates_real_driver_preserving_rng_validation_and_restart(self):
        student, world = LargeStudent("cuda"), World("cpu")
        sim = LeaguePractice()
        self.addCleanup(sim.close)
        previous = world.state()
        del previous["adaptive"]
        self.assertEqual(world.report(), World("cpu", previous).report())
        before = student.model.actor.weight.detach().clone()
        rng = torch.cuda.get_rng_state()
        for mode in (1, 2, 3):
            decisions, optimized, steps = practice(sim.handovers, student, world.adaptive, mode,
                                                  4143+mode, branch_sources)
            self.assertGreater(steps, 0)
            self.assertGreater(optimized, 0)
            self.assertLessEqual(optimized, 2*decisions)
            self.assertLessEqual(decisions, TICKS*64)
        self.assertFalse(torch.equal(student.model.actor.weight, before))
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertFalse(student.validation.rows)
        self.assertEqual(world.adaptive.batches, 3)
        self.assertEqual(world.counts["updates"], 0)
        self.assertEqual(world.sequences.counts["groups"], 0)
        self.assertEqual(world.report(), World("cpu", world.state()).report())
