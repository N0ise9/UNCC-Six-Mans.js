"""Integration of mixed-partner rehearsal and independent team checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from gpu_fields import LIBRARY
from league_design_sim import Practice, Step
from league_large_lessons import LargeStudent
from league_rewards import KEYS
from league_team_aerial import high_ball
from league_team_starts import FIELDS, TEST_SEED, build
from league_teamwork import Teamwork, _generation, _lineup, focus
from tests.league.neural_league_team_metrics_test import Scene


class Cases(TestCase):
    def test_fresh_training_and_locked_review_on_both_colors(self):
        for mode in (2, 3):
            (state, clock), actors, high = build(mode, TEST_SEED, "cpu", evaluation=True)
            other = build(mode, TEST_SEED, "cpu", evaluation=False)
            self.assertEqual(sum(high), 16)
            self.assertEqual({a//mode for a in actors}, {0, 1})
            self.assertTrue((clock[:, 0] > 6).all())
            self.assertTrue((state[:, 9:].reshape(FIELDS, -1, 19)[..., 2] == 17.).all())
            self.assertTrue((state != other[0][0]).any(1).all())
            again = build(mode, TEST_SEED, "cpu", evaluation=True)
            torch.testing.assert_close(again[0][0], state)
            self.assertEqual(again[1], actors)
            with self.assertRaises(ValueError):
                build(mode, TEST_SEED, "cpu", evaluation=True, frames=object())

    def test_sides_and_generations_alternate(self):
        partners = ("aggressive", "passive", "erratic", "nexto", "champion")
        self.assertEqual({_lineup(i, partners) for i in range(10)},
                         {(mode, name) for mode in (2, 3) for name in partners})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            current = dict(update=100, design=dict(name="large"))
            for update in (14, 26, 70, 91, 100, 105):
                torch.save(dict(current, update=update), root/f"large-{update}.pt")
            self.assertEqual([_generation(root, current, i)["update"] for i in range(7)],
                             [100, 91, 100, 70, 100, 26, 100])

    def test_only_the_focal_seats_are_optimized(self):
        for mode in (2, 3):
            ids = torch.arange(4*mode)
            rows = [Step(*(ids+i for i in range(11))) for _ in range(2)]
            selected, seats = focus(rows, (mode-1, 2*mode-1), mode)
            self.assertEqual(seats.tolist(), [mode-1, mode*4-1])
            for actual in selected:
                for i, value in enumerate(actual):
                    torch.testing.assert_close(value, seats+i)

    def high_trajectory(self, fail=None):
        scene = Scene(3, (0, 5), ticks=32)
        scene.drive(scene.actor, -1400., 950., 1., lead=True)
        scene.x[:3, ..., 11] = 1
        scene.x[3:, ..., 2] = 550./2050.
        scene.x[3:, ..., 5] = 350./2300.
        scene.x[3:, ..., 17] = (130. if fail == "low" else 220.)/2050.
        scene.a[2, :, 5] = 0. if fail == "coast" else 1.
        scene.touches[13, scene.roster, scene.actor] = True
        scene.credits[13, scene.roster, scene.actor, KEYS.index("touch")] = .02
        scene.x[14:, ..., 19] = 750./6000.
        if fail != "stalled":
            scene.x[14:, ..., 16] += torch.arange(1, 20)[:, None, None]*.005
        if fail == "demo":
            scene.done[6] = True
        if fail == "partner":
            scene.touches[11, scene.roster, scene.partner] = True
        if fail == "cut":
            scene.credits[8, scene.roster, scene.actor, KEYS.index("rotation")] = -.02
        if fail == "conceded":
            scene.scores[20] = torch.tensor([-1., 1.])
        if fail == "spoiled":
            scene.credits[15, scene.roster, scene.actor, KEYS.index("shot")] = .15
            scene.touches[16, scene.roster, scene.actor] = True
            scene.credits[30, scene.roster, scene.actor, KEYS.index("shot")] = -.15
        if fail == "second":
            scene.x[0, ..., 26] = .5
        x = scene.x.flatten(1, 2)
        z = torch.zeros(x.shape[1])
        rows = [Step(x[i], x[i], z, scene.a[i], scene.a[i], z, z, z,
                     scene.active[i], scene.active[i], scene.done[i]) for i in range(scene.ticks)]
        return high_ball(scene.mode, scene.actors, (True, True), rows, list(scene.scores),
                         list(scene.credits), dict(touches=scene.touches, end=x[-1]))

    def test_launch_high_first_touch_and_useful_flight_are_all_required(self):
        count, bonus = self.high_trajectory()
        self.assertEqual(count, (2, 2))
        self.assertTrue(bonus[2:13].gt(0).all())
        self.assertFalse(bonus[13:].any())
        for mistake in ("coast", "low", "stalled", "demo", "partner", "cut", "conceded", "spoiled", "second"):
            with self.subTest(mistake=mistake):
                count, bonus = self.high_trajectory(mistake)
                self.assertEqual(count, (0, 0 if mistake == "second" else 2))
                self.assertFalse(bonus.any())


@skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
class CudaTeamwork(TestCase):
    def test_fixed_checks_do_not_train_but_practice_does(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        state = dict(trained=100)
        team = Teamwork(home, state, "cuda")
        student, sim = LargeStudent("cuda"), Practice()
        self.addCleanup(sim.close)
        weights = [w.detach().clone() for w in student.model.parameters()]
        rng = torch.cuda.get_rng_state()
        with patch("league_teamwork.TICKS", 10):
            team.assess(sim, student, {}, 100, 850, lambda:True)
            self.assertFalse(team.state["history"])
            team.assess(sim, student, {}, 100, 850, lambda:False)
            self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng))
            self.assertTrue(all(torch.equal(w, p) for w, p in zip(weights, student.model.parameters())))
            self.assertEqual(len(team.state["history"]), 1)
            self.assertEqual(team.state["practice"]["batches"], 0)
            self.assertNotIn("outcomes", team.state["practice"])
            self.assertEqual(Teamwork(home, state, "cuda").state["next"], 500)
            samples, optimized, steps = team.practice(sim, student, {}, 101, None)
        self.assertLessEqual(samples, 10*FIELDS)
        self.assertGreater(steps, 0)
        self.assertTrue(any(not torch.equal(w, p) for w, p in zip(weights, student.model.parameters())))
        self.assertEqual(team.state["practice"]["optimized"], optimized)
        totals = team.state["practice"]["outcomes"]
        self.assertEqual(totals["criteria"], team.state["history"][-1]["criteria"])
        self.assertEqual((totals["batches"], totals["fields"]), (1, FIELDS))
        self.assertEqual(len(totals["counts"]), 8)
        self.assertTrue(all(0 <= won <= known <= FIELDS for won, known in totals["counts"].values()))
