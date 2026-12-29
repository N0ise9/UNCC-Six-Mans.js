"""Exercise actual snapshot boundaries without relying on GPU or worker timing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

import competitive_checks as checks
import competitive_course as course
from competitive_memory import remember
from competitive_train import Training, _restore
from match_freedom import DirectLearner, INPUTS
from match_moves import SPAWNS, STEPS, Strategy
from match_opponents import NAMES
from match_retention import Retention


def rows(n, ok=True):
    return [(i//2 % 3+1, ok, {"Outcome": ok}) for i in range(n)]


def packet(size=2, fields=2):
    shape = (16, fields*size)
    b = SimpleNamespace(x=torch.zeros((*shape, INPUTS)), executed=torch.zeros((*shape, 8)))
    for key in ("terminal", "touched", "goals", "conceded", "contested", "policy"):
        setattr(b, key, torch.zeros(shape, dtype=torch.bool))
    b.policy.fill_(True)
    b.executed[..., 0] = .75
    b.terminal[-1] = True
    return b


class Memory(TestCase):
    def setUp(self):
        self.b = packet()
        self.b.goals[13, :2] = self.b.terminal[13, :2] = True
        self.b.touched[9, 1] = True
        self.b.x[10, 1, 19] = .3
        self.b.x[9, 1, 0] = .5
        self.memory = Retention()

    def test_real_shot_keeps_only_the_causal_preceding_executed_controls(self):
        self.assertEqual(remember(self.memory, self.b, 2), 1)
        self.assertEqual(remember(self.memory, self.b, 2), 0)
        record, = Retention(self.memory.state()).entries
        self.assertEqual(record[:2], ("autonomous", "shot"))
        self.assertEqual(record[2][-1, 0], .5)
        self.assertTrue((record[3][:, 0] == .75).all())

    def test_opponent_shots_never_enter_learner_memory_on_a_flexible_field(self):
        self.b.learner = torch.ones_like(self.b.terminal)
        self.b.learner[:14, :2] = False
        self.assertEqual(remember(self.memory, self.b, 2), 0)
        self.b.learner.logical_not_()
        self.assertEqual(remember(self.memory, self.b, 2), 1)

    def test_no_kickoff_redirect_simultaneous_touch_deflection_or_post_goal_credit(self):
        for key, index in (("contested", (10, 1)), ("terminal", (5, 1)),
                           ("touched", (9, 0)), ("x", (6, 1, 13)), ("conceded", (13, 1))):
            with self.subTest(key=key):
                getattr(self.b, key)[index] = True
                self.assertEqual(remember(self.memory, self.b, 2), 0)
                getattr(self.b, key)[index] = False
        self.b.x[9, 1, 19] = .29
        self.assertEqual(remember(self.memory, self.b, 2), 0)
        self.b.x[9, 1, 19] = 0.
        self.b.policy.zero_()
        self.assertEqual(remember(self.memory, self.b, 2), 0)


class Pipelined(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        t = self.t = Training(Path(folder.name))
        t.folder.mkdir()
        t.report = course.new_course(123)
        t.report.update(academy={}, parentSteps=0, gpuPractice=dict(
            starts=0, decisions=0, rawDecisions=0, seconds=0., updates=0, waves=0))
        t.state = course.fresh_state()
        t.state.update(gpuWindow=0, nextPrecision=20)
        t.reference, t.foundation = (), {}
        t.model = DirectLearner("cpu")
        t.model.memory = Retention()
        t.model.launches = torch.zeros(len(SPAWNS), STEPS, 8).numpy()
        t.model.launches[:, 0, 0] = 1.
        t.model.strategy = Strategy("cpu")
        t.pool = Mock(workers=12)
        t.pool.snapshot.return_value = {}
        t.gpu = SimpleNamespace(train=self.train, last_batch=packet(),
                                actor=SimpleNamespace(optimizer=t.model.optimizer))
        t.examiner = checks.Examiner(t, None)
        self.addCleanup(t.examiner.close)

    def train(self, model, skill, nonce, update):
        model.optimizer.zero_grad()
        sum(p.sum() for p in model.model.parameters()).backward()
        model.optimizer.step()
        return dict(starts=2, decisions=64, rawDecisions=54, seconds=.1, updates=1,
                    mode=2, kl=.001, moveOffered=12, moveChosen=10, launchChosen=8,
                    moveUpdates=1, moveKl=.001)

    def test_blocked_cpu_does_not_stop_learning_or_change_graded_driver(self):
        t = self.t
        entered, release = Event(), Event()
        def wave(fn, args):
            entered.set()
            if not release.wait(10):
                raise TimeoutError
            games = []
            for _, _, frozen, (area, mode, side, tier, seed, training), _ in args:
                self.assertFalse(training)
                self.assertTrue((frozen.weights[0] == initial).all())
                games.append(dict(source="contested", area=area, mode=mode, side=side,
                                  tier=tier, training=False, rival=NAMES[tier-1], paths=[],
                                  passed=True, checks={"Outcome": True}))
            return games
        t.pool.wave.side_effect = wave
        t.state["gpuWindow"] = checks.PRACTICE_WAVES-1
        t.accelerate()
        initial = t.model.export().weights[0].copy()
        try:
            with patch("match_train._lan_playing", return_value=False):
                t.advance()
                self.assertTrue(entered.wait(5))
                t.advance()
                self.assertEqual(t.report["updates"], 3)
                self.assertEqual(t.report["testingUpdate"], 1)
                self.assertEqual(t.report["attempts"], 0)
                self.assertEqual(t.report["gpuPractice"]["duringTests"], 2)
                self.assertFalse((t.model.export().weights[0] == initial).all())
                self.assertEqual(len(t.state["pending"]["rows"]), 0)
        finally:
            release.set()
        t.examiner.poll(wait=True)
        self.assertEqual(len(t.state["pending"]["rows"]), 12)
        t.checkpoint()
        saved = torch.load(t.path, weights_only=True, map_location="cpu")
        restored = _restore("cpu", saved["learner"])
        self.assertEqual(restored.steps, 3)
        t.state = saved["course"]
        checks.pin(t)
        self.assertTrue((checks.driver(t.state["frozen"]).weights[0] == initial).all())
        self.assertEqual(t.report["testedStarts"], 12)
        self.assertEqual(t.report["gpuPractice"]["starts"], 6)

    def test_placement_exam_and_retention_certify_one_copy_while_live_driver_changes(self):
        t = self.t
        course.set_tier(course.current(t.report), 7)
        course.current(t.report)["qualified"] = True
        t.report["active"] = "defense"
        course.set_tier(course.current(t.report), 7)
        course.begin(t.report, t.state, "placement", "defense")
        checks.pin(t)
        frozen = t.state["frozen"]
        for kind, n in (("placement", 120), ("exam", 600), ("retention", 300)):
            self.assertEqual(t.phase(), kind)
            t.accelerate()
            checks.grade(t, rows(n))
        self.assertEqual([h["update"] for h in t.state["history"]], [0]*3)
        self.assertEqual(t.report["active"], "challenge")
        qualified = torch.load(t.folder/"qualified.pt", weights_only=True)
        self.assertEqual(qualified["competitiveUpdates"], 0)
        self.assertEqual(t.report["updates"], 3)
        for k, value in frozen["model"].items():
            torch.testing.assert_close(value, qualified["model"][k])
        self.assertNotIn("frozen", t.state)

    def test_resume_legacy_partial_exam_and_reject_a_lost_pin(self):
        t = self.t
        course.begin(t.report, t.state, "placement", "kickoff")
        course.assessed(t.report, t.state, rows(12))
        checks.pin(t)
        t.accelerate()
        del t.state["frozen"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            checks.pin(t)
