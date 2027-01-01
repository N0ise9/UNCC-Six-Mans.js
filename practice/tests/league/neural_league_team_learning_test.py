"""Physical constraints, pass attribution, and independent training counts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from league_passing import RECEPTION
from league_team_starts import KINDS, TEST_SEED, build
from league_teamwork import CRITERIA, Teamwork, record_practice
from tests.league.neural_league_passing_test import Pitch


class TeamLearning(TestCase):
    def test_forward_redirect_requires_real_travel_over_the_incoming_path(self):
        for mode in (2, 3):
            for side in (0, 1):
                p = Pitch(mode, side, n=4)
                p.f.ball[:, 0] = 1800.
                p.f.cars[..., 0] = 1800.
                p.send()
                # Same incoming 1300 uu/s in all four fields. One real
                # redirect, a stall, a coast and a parked deflection.
                p.f.cars[3, p.b, 4] = 0.
                p.check(p.b, speed=1860.)
                for i in range(6):
                    p.f.ball[:, 1] += p.sign*torch.tensor([124., 30., 87., 124.])
                    paid = p.play()
                    if i < 5:
                        self.assertFalse(paid.any() or p.state.reception.any())
                self.assertEqual(paid.count_nonzero(), 1)
                self.assertAlmostEqual(float(paid[1, 0, p.a]), .08)
                self.assertEqual(p.state.reception.count_nonzero(), 1)
                self.assertAlmostEqual(float(p.state.reception[0, p.b]), RECEPTION)
                p.check()
                self.assertFalse(p.state.reception.any())

    def test_redirect_cannot_outlive_an_interruption_or_supply_its_own_distance(self):
        for reason in ("opponent", "teammate", "self", "danger", "reset", "demo", "deadline", "graze"):
            with self.subTest(reason=reason):
                p = Pitch(3)
                p.f.ball[:, 0] = 1800.
                p.f.cars[..., 0] = 1800.
                p.send(delay=39 if reason == "deadline" else 8)
                p.check(p.b, speed=1450. if reason == "graze" else 1860.)
                for i in range(7):
                    p.f.ball[:, 1] += p.sign*124.
                    p.unsafe[0, p.b] = i == 1 and reason == "danger"
                    p.restart[0] = i == 1 and reason == "reset"
                    p.f.cars[0, p.a, 18] = float(i == 1 and reason == "demo")
                    hit = {"opponent": p.rival, "teammate": p.b+1, "self": p.b}.get(reason)
                    p.check(*([hit] if hit is not None and i == 1 else []), useful=False)
                    self.assertFalse(p.state.reception.any())

    def test_challenges_allow_time_to_yield_and_rotations_still_require_work(self):
        for mode in (2, 3):
            for seed in (TEST_SEED, 5509, 9981):
                (state, _), actors, _ = build(mode, seed, "cpu", evaluation=seed == TEST_SEED)
                cars = state[:, 9:].reshape(len(state), 2*mode, 19)
                conditions = {0: set(), 1: set()}
                for i, a in enumerate(actors):
                    sign = 1 if a < mode else -1
                    car = cars[i, a]
                    ball = state[i, :3]
                    kind = KINDS[i % len(KINDS)]
                    if kind == "challenge":
                        self.assertGreater(float((car[:2]-ball[:2]).norm()), 1400.)
                    if kind == "rotate":
                        self.assertGreater(float((car[1]-ball[1])*sign), 100.)
                        conditions[a//mode].add(bool(car[4]*sign < 0))
                self.assertTrue(all(True in v for v in conditions.values()))

    def test_measurement_version_and_simulated_outcomes_are_separate(self):
        practice = dict(batches=50, passes=dict(passes=11, frames=37))
        old = [dict(update=881, modes={})]
        state = dict(version=1, next=300, history=old, practice=practice)
        with TemporaryDirectory() as root:
            team = Teamwork(Path(root), dict(trained=204, teamwork=state), "cpu")
            self.assertEqual(team.state["next"], 205)
            self.assertEqual(team.state["criteria"], CRITERIA)
            self.assertEqual(team.state["history"], old)
            record_practice(practice, 64, {"rotation": (1, 14), "passing": (0, 2)})
            record_practice(practice, 64, {"rotation": (3, 12), "passing": (1, 2)})
            self.assertEqual(practice["outcomes"], dict(criteria=CRITERIA, fields=128, batches=2,
                             counts={"rotation": [4, 26], "passing": [1, 4]}))
            self.assertEqual(practice["passes"], dict(passes=11, frames=37))
            resumed = Teamwork(Path(root), dict(trained=205, teamwork=state), "cpu")
            self.assertEqual(resumed.state["next"], 205)
