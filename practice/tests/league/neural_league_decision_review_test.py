from types import SimpleNamespace
from unittest import TestCase, skipUnless

import torch

from gpu_fields import LIBRARY
import league_decision_review as review
from league_rewards import KEYS
from league_progress import replay_scores


class Decisions(TestCase):
    def test_only_related_axes_change(self):
        x = torch.zeros(2, 48)
        x[:, 10] = .3
        base = torch.tensor([[.1, .5, .7, .2, 0., 0., 1., 0.]]).repeat(2, 1)
        sample = torch.tensor([[-.4, .8, -1., .3, 0., 1., 0., 1.]]).repeat(2, 1)
        air = torch.tensor([True, False])
        alternatives = review.alternatives(x, base, sample, air)
        self.assertTrue(torch.equal(alternatives[:, 0], base))
        self.assertEqual(alternatives[0, :, 6].tolist(), [1.]*8)
        self.assertEqual(alternatives[0, 2, 5], 0.)
        self.assertEqual(alternatives[0, 3, 2:6].tolist(), [0., 0., 0., 1.])
        self.assertEqual(alternatives[0, 4, 2], -1.)
        self.assertEqual(alternatives[0, 7, 2], 1.)
        self.assertFalse(alternatives[1, :, 5].any())
        with self.assertRaises(ValueError):
            review.compare(None, None, SimpleNamespace(held_out=True), [], 0)

    def test_credit_requires_first_contact_and_verified_follow_through(self):
        x = torch.zeros(30, 9, 32)
        mine = torch.zeros(30, 9, dtype=torch.bool)
        mine[2] = True
        other = torch.zeros_like(mine)
        other[2, 1] = True
        other[4, 2] = True
        credits = torch.zeros(30, 9, len(KEYS))
        credits[2, :, KEYS.index("touch")] = .01
        credits[2, 3, KEYS.index("touch")] = 0.
        credits[7, 4, KEYS.index("shot")] = -.1
        live = torch.ones_like(mine)
        live[5:, 5] = False
        scores = torch.zeros_like(mine, dtype=torch.float)
        scores[16, 6] = -1.
        x[3:, :, 16] = .04  # motion before or within the hit
        x[6:, :8, 16] += .04
        x[-1, 7, 27] = 1.
        good, _, _ = review.grade(x, x[-1], mine, other, credits, live, scores)
        self.assertEqual(good.tolist(), [True]+[False]*8)

    def test_no_lesson_for_tie_or_speed_alone(self):
        value = torch.tensor([[1.,1.01,1.], [1.,1.1,0.], [0.,0.,0.], [3.,1.,2.]])
        choice, better = review.winners(value > 0, value)
        self.assertEqual(better.tolist(), [False, True, False, False])
        self.assertEqual(int(choice[1]), 1)

    def test_progress_balances_missed_and_extra_actions(self):
        counts = dict(games=9, waits=100, presses=20, timed=15, predicted=25, falsePress=10,
                      falseBack=5, directional=10, matchedDirectional=6, neutral=4, matchedNeutral=3)
        data = dict(changes=dict(mae=.1), planning=dict(games=9, timing={}, horizons=[]), secondJump=counts)
        scores = replay_scores(data)
        self.assertEqual([scores[k] for k in ("dodge", "doubleJump", "preserve", "backError")],
                         [.6, .75, .9, .05])
        self.assertAlmostEqual(scores["secondTiming"], 2./3, places=5)
        counts["games"] = 8
        self.assertNotIn("dodge", replay_scores(data))

    @skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
    def test_recreate_real_lead_up_and_keep_rng_out_of_comparison(self):
        from league_design_sim import Practice
        from league_large_lessons import LargeStudent
        from league_large_play import branch_sources
        from league_skill_starts import build
        sim = Practice()
        self.addCleanup(sim.close)
        with torch.random.fork_rng():
            torch.manual_seed(23)
            student = LargeStudent("cuda")
            initial, info = build(2, 23, student.bias.device, ("boost", "aerial", "recovery", "attack")*2)
            n = len(initial[0])
            prior = torch.zeros(n*4, *student.model.history_shape, device="cuda")
            previous = torch.zeros(n, 4, 8, device="cuda")
            probe = SimpleNamespace(held_out=False, prepared=(initial, info), seats=lambda: (prior, previous))
            rows, _ = sim.play({"large": student}, 2, initial, 23, 24, previous=previous, prior=prior,
                               sources=branch_sources(info, student.bias.device))
            saved = torch.cuda.get_rng_state()
            lesson = review.compare(sim, student, probe, rows, 23)
            self.assertTrue(torch.equal(saved, torch.cuda.get_rng_state()))
            self.assertIsNotNone(lesson)
            stats = review.teach(student, lesson)
            self.assertEqual(stats["reviewDiverged"], 0)
            self.assertGreater(stats["reviewGround"]+stats["reviewAir"], 0)
            self.assertEqual(stats["reviewSteps"], int(stats["reviewCommands"] > 0))
