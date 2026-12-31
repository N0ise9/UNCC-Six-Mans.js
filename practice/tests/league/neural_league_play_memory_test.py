"""Lifetime, provenance and real current-play attribution for practice memory."""
from io import BytesIO
from unittest import TestCase

import torch

from competitive_memory import remember
from league_play_memory import KEEP, KINDS, SLOTS, PlayMemory
from league_rewards import KEYS
from match_retention import Retention
from tests.league.neural_league_memory_test import START, T, evidence, records


def play(kinds=("shot",), mode=2):
    b = evidence(kinds, mode)
    b.proposal = torch.full_like(b.policy, -1, dtype=torch.long)
    b.movements = torch.zeros(*b.policy.shape, 12)
    return b


def choose(b, kind="shot", seat=0):
    b.proposal[START:T+1, seat] = KINDS.index(kind)*KEEP
    b.policy[START:T+1, seat] = b.mid_active[START:T+1, seat] = False
    b.movements[START+1:T+1, seat, 11] = 1.


def run(a, b, update=100, size=2):
    remember(Retention(), b, size, archive=a, update=update)
    return a.report()["modes"][str(size)]


class Memory(TestCase):
    def test_new_plays_survive_generations_and_keep_source_through_reuse(self):
        a = PlayMemory(90)
        b = play(KINDS)
        self.assertEqual(len(run(a, b)), len(KINDS))
        for i, k in enumerate(KINDS):
            choose(b, k, i*2)
        before = b.x.clone()
        for kind, stats in run(a, b, 105).items():
            self.assertEqual(stats, dict(kept=1, fromUpdate=100, offers=1, uses=1,
                                         successes=1, failures=0, retired=0), kind)
        torch.testing.assert_close(b.x, before)
        self.assertEqual(a.report()["modes"]["3"], {})
        self.assertFalse(a.export(3)[1].any())
        self.assertEqual(a.export(2)[1].shape, (SLOTS, 8, 8))
        buf = BytesIO()
        torch.save(a.state(), buf)
        buf.seek(0)
        copy = PlayMemory(105, torch.load(buf, weights_only=True))
        self.assertEqual(copy.report(), a.report())
        torch.testing.assert_close(copy.export(2), a.export(2))
        self.assertEqual(run(copy, b, 900)["shot"]["successes"], 2)
        self.assertEqual(a.report()["modes"]["2"]["shot"]["successes"], 1)

    def test_compatible_or_full_competes_on_score_and_cannot_displace_revalidated(self):
        a = PlayMemory(50)
        (mode, update, kind, score, x, controls), = records(play(), update=60)
        def admit(q, z=0.):
            states = x.copy()
            states[:, 2] = z
            return a.offer(mode, update+q, kind, q, states, controls)
        self.assertTrue(admit(2))
        self.assertFalse(admit(1))
        self.assertTrue(admit(3))
        self.assertTrue(admit(5, .4))
        self.assertTrue(admit(7, .7))
        self.assertFalse(admit(1, 1.))
        self.assertTrue(admit(4, 1.))
        b = play()
        choose(b)
        stats = run(a, b)["shot"]
        self.assertEqual((stats["kept"], stats["fromUpdate"]), (3, 64))
        self.assertFalse(admit(9, 1.))
        self.assertEqual(a.version[2], 5)
        self.assertEqual(a.version[3], 0)
        for row in a.rows[2]:
            if row:
                row["proven"] = True
        self.assertFalse(admit(6))
        self.assertTrue(admit(9))
        self.assertEqual(sum(row["proven"] for row in a.rows[2] if row), 2)

    def test_rejections_interruptions_and_other_seats_are_not_successes_or_failures(self):
        for case in ("rejected", "interrupted", "rival", "different", "late", "earlier", "team"):
            with self.subTest(case=case):
                a = PlayMemory(100)
                b = play()
                run(a, b)
                choose(b)
                if case == "rejected":
                    b.policy[START, 0] = True
                if case == "interrupted":
                    b.policy[START+1, 0] = True
                if case == "rival":
                    b.learner[:, 0] = False
                if case == "different":
                    b.proposal[T, 0] = 0
                if case == "late":
                    b.proposal[:T+1] = -1
                    b.proposal[-1, 0] = KINDS.index("shot")*KEEP
                    b.policy[-1, 0] = False
                if case == "earlier":
                    b.movements[START, 0, 11] = 1.
                if case == "team":
                    b.touched[T+1, 1] = True
                s = run(a, b)["shot"]
                self.assertEqual(s["offers"], int(case not in ("rival", "earlier")))
                self.assertEqual(s["uses"], int(case not in ("rival", "earlier", "rejected")))
                self.assertEqual(s["successes"]+s["failures"], 0)

    def test_repeated_personal_failures_retire_one_play_and_success_resets_count(self):
        a = PlayMemory(100)
        b = play()
        run(a, b)
        choose(b)
        def fail():
            lost = play()
            choose(lost)
            lost.goals.zero_()
            lost.conceded[T+5, 0] = True
            lost.credits[T+5, 0, KEYS.index("ownGoal")] = -.6
            return run(a, lost, 110)["shot"]
        fail()
        fail()
        run(a, b, 110)
        fail()
        self.assertEqual(fail()["kept"], 1)
        self.assertEqual(fail(), dict(kept=0, fromUpdate=None, offers=6, uses=6,
                                      successes=1, failures=5, retired=1))
        self.assertFalse(a.export(2)[1].any())
        self.assertEqual(run(a, play(), 120)["shot"]["fromUpdate"], 120)

    def test_early_contact_needs_a_contiguous_approach_and_the_real_goal(self):
        for length, scored in ((6, True), (4, False), (3, True), (4, True)):
            a = PlayMemory(100)
            b = play()
            run(a, b)
            choose(b)
            first = T+1-length
            b.proposal[:first] = -1
            b.policy[:first] = b.mid_active[:first] = True
            b.movements[:first+1] = 0.
            if not scored:
                b.goals.zero_()
            s = run(a, b, 110)["shot"]
            self.assertEqual(s["uses"], 1)
            self.assertEqual(s["successes"], int(scored and length >= 4))

    def test_negative_challenge_has_to_belong_to_the_actual_approach(self):
        a = PlayMemory(100)
        b = play(("challenge",))
        run(a, b)
        choose(b, "challenge")
        b.touched.zero_()
        b.credits.zero_()
        b.credits[T, 0, KEYS.index("challenge")] = -.025
        self.assertEqual(run(a, b)["challenge"]["failures"], 0)
        b.credits[T+8, 0, KEYS.index("challenge")] = -.025
        self.assertEqual(run(a, b)["challenge"]["failures"], 1)
        b.terminal[T+2, 0] = True
        self.assertEqual(run(a, b)["challenge"]["failures"], 1)

    def test_corrupt_or_future_rows_never_drive(self):
        a = PlayMemory(100)
        run(a, play(("save",)), 104)
        with self.assertRaises(ValueError):
            PlayMemory(103, a.state())
        for field in ("key", "controls"):
            data = a.state()
            data["rows"][2][0][field].fill_(float("nan"))
            with self.assertRaises(ValueError):
                PlayMemory(104, data)
