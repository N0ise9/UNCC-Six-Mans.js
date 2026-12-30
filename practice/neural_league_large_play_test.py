"""Persistent regulation, replay overlap and isolated champion handoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from types import SimpleNamespace

import torch

from gpu_fields import LIBRARY
from gpu_match import SECONDS, HZ
from league_large_lessons import LargeStudent
from league_large_play import Regulation
import league_large_train as training


@skipUnless(torch.cuda.is_available() and LIBRARY.is_file(), "Native CUDA physics required")
class LongGames(TestCase):
    @torch.no_grad()
    def test_graph_replay_preserves_clock_credit_history_and_matches_real_steps(self):
        torch.manual_seed(203)
        student = LargeStudent("cuda")
        caller = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            slow = Regulation(2, student, 31415, seats=16, capture=False)
            self.addCleanup(slow.close)
            fast = Regulation(2, student, 31415, seats=16)
            self.addCleanup(fast.close)
            for game in (slow, fast):
                game.timer.kickoff.zero_()
                game.timer.left.fill_(100)
            for i in range(2):
                rng = torch.cuda.get_rng_state()
                a, left, events = slow.play(5, None)
                final = torch.cuda.get_rng_state()
                torch.cuda.set_rng_state(rng)
                b, right, observed = fast.play(5, None)
                self.assertTrue(torch.equal(final, torch.cuda.get_rng_state()))
                self.assertEqual(events, observed)
                self.assertTrue(torch.equal(left, right))
                self.assertTrue((fast.timer.left == 95-5*i).all())
                self.assertFalse(torch.equal(b[0].a, b[1].a))
                self.assertEqual(int(b[0].past[0, :, -1].sum()), 5*i)
                for x, y in zip(a, b, strict=True):
                    for key in x._fields:
                        torch.testing.assert_close(getattr(x, key), getattr(y, key), rtol=0, atol=0)
            fast.timer.overtime.fill_(True)
            fast.timer.extra.fill_(SECONDS*HZ-1)
            rows, _, observed = fast.play(2, None)
            self.assertEqual(observed[5:], [4, 4])
            self.assertTrue(rows[0].terminal.all())
            self.assertFalse(rows[1].terminal.any())
            self.assertFalse(rows[1].past.any())
            self.assertTrue((fast.timer.left == SECONDS*HZ).all())
            stream.synchronize()


class Review(TestCase):
    def setUp(self):
        home = Path(self.enterContext(TemporaryDirectory()))
        t = self.t = training.LargeTraining(home, 1)
        for subdir in ("competitive", "match", "academy"):
            (home/subdir).mkdir()
            (home/subdir/"enabled").touch()
        t.folder.mkdir()
        (t.folder/"design.enabled").touch()
        self.assertTrue(t.stopped())
        (t.folder/training.ENABLED).touch()
        self.assertFalse(t.stopped())
        self.enterContext(patch.object(t, "save"))
        self.enterContext(patch.object(t, "publish"))
        t.students = {"large": SimpleNamespace(model="learning")}
        t.teacher = SimpleNamespace(driver="previous")
        t.template = t.champion = {"update": 91}
        t.ledger, t.test = [], None
        t.s = dict(incumbent="large", large=True, stage="practice", simStats=dict(optimized=255),
                   trained=384, validation=1, offset=200, reference=115, champion=91, cycle=1, reviews=7)
        t.rows = {"large": {}}
        self.enterContext(patch.object(training.check, "drills", return_value={}))
        self.enterContext(patch.object(training.check, "freeze", side_effect=lambda name, update, *_:
                                dict(update=update, name=name, handoff=dict(latencyMs=.4))))

    def test_reference_comparison_is_not_a_promotion_and_does_not_reset_new_learning(self):
        t = self.t
        t.begin_assessment()
        self.assertEqual(t.trial["candidate"]["update"], 584)
        self.assertEqual(t.trial["reference"]["name"], "previous")
        t.trial["scores"] = dict.fromkeys(range(12), (2, 0))
        t.s.update(games=12, trained=444, waves=60)
        t.assess()
        self.assertEqual(t.test["candidate"]["update"], 584)
        self.assertEqual(t.test["champion"]["update"], 91)
        self.assertEqual(t.s["planned"], 72)
        t.test["scores"] = dict.fromkeys(range(72), (0, 1))
        t.test["done"] = True
        with patch.object(t, "promote") as promote:
            t.confirmation()
            promote.assert_not_called()
        self.assertEqual(t.s["champion"], 91)
        self.assertEqual(t.s["stage"], "practice")
        self.assertEqual(t.s["waves"], 60)
        self.assertEqual(t.s["target"], training.BLOCK)
        self.assertEqual(t.s["trained"], 444)
        self.assertEqual(list(t.students), ["large"])

    def test_rejects_missing_reinforcement_and_validation(self):
        t = self.t
        for count, valid in ((0, 1), (10, 0)):
            t.s.update(simStats={"optimized": count}, validation=valid)
            with self.assertRaises(RuntimeError):
                t.begin_assessment()
