"""Verify exercise truncation, GPU control latency and shared learning."""
from unittest import TestCase, skipUnless

import torch

from competitive_gpu import Delay, Practice, schedule
from competitive_train import Training
from gpu_actor import Actor
from gpu_fields import LIBRARY, _load
from match_freedom import DirectLearner, INPUTS
from match_moves import SPAWNS, STEPS, Strategy
from match_retention import Retention
from neural_sparring import available
from policy import HOME


class CompetitiveGPU(TestCase):
    def test_delayed_opponent_runs_at_normal_decision_rate_and_resets_per_seat(self):
        cmd = torch.ones(2, 8)
        demo = torch.zeros(2)
        delay = Delay(cmd)
        delay.reset(1)
        for tick in range(6):
            self.assertFalse(delay.step(cmd, demo).any())
        demo[1] = 1
        expected = cmd.clone()
        expected[1] = 0.
        torch.testing.assert_close(delay.step(-cmd, demo), expected)
        delay.reset(7)
        torch.testing.assert_close(delay.step(-cmd, demo.zero_()), -cmd)
        delay.reset(2)
        self.assertFalse(delay.step(cmd, demo).any())

    def test_weak_mode_gets_new_rehearsals_and_team_drills_never_run_solo(self):
        skill = dict(area="kickoff", focusMode=3)
        self.assertEqual([schedule(skill, i) for i in range(6)], [3, 1, 3, 2, 3, 3])
        self.assertEqual([schedule(dict(area="passing"), i) for i in range(4)], [2, 3, 2, 3])

    def test_full_speed_rehearsals_keep_whole_teams_and_both_colors_together(self):
        cmd = torch.ones(16*3, 8)
        delay = Delay(cmd)
        delay.reset(3, 3)
        picked = delay.step(cmd, torch.zeros(48))
        expected = torch.tensor([1., 1., 0., 0., 0., 0., 0., 0.]*2)
        torch.testing.assert_close(picked.view(16, 3, 8).mean((1, 2)), expected)
        delay.reset(7, 3)
        torch.testing.assert_close(delay.step(cmd, torch.zeros(48)), cmd)

    def test_decisions_after_goals_do_not_affect_critic_or_actor(self):
        a = Actor(0, "cpu", None)
        b = Actor(0, "cpu", None)
        x = torch.randn(6, 2, INPUTS)
        x[..., -8:] = 0.
        draw = a.sample(x)
        done = torch.zeros_like(draw.value, dtype=torch.bool)
        done[1, 0] = done[-1, :] = True
        rewards = torch.ones_like(draw.value)
        mask = torch.ones_like(done)
        mask[1, 0] = False
        def update(actor):
            return actor.update(x, draw.action, draw.log_prob, draw.value, rewards, done, x[0],
                                policy_mask=mask, first_play_only=True, epochs=1)
        r = update(a)
        self.assertEqual((r["decisions"], r["rawDecisions"]), (8, 7))
        rewards[2:, 0] = 2000.
        x[2:, 0] = 100.
        self.assertEqual(update(b), r)
        for u, v in zip(a.model.parameters(), b.model.parameters()):
            torch.testing.assert_close(u, v, rtol=0, atol=0)

    def test_no_acceleration_during_frozen_assessments(self):
        t = Training(HOME)
        t.gpu = object()
        t.state = dict(pending=dict(kind="placement"))
        with self.assertRaisesRegex(ValueError, "assessment"):
            t.accelerate()

    @skipUnless(LIBRARY.is_file() and torch.cuda.is_available() and available(HOME / "sparring/nexto"),
                "Requires CUDA physics and verified local opponent")
    def test_cuda_practice_updates_same_learner_and_its_own_optimizer_then_resumes(self):
        if not hasattr(_load(), "norm_load"):
            self.skipTest("Rebuild optional GPU bridge")
        model = DirectLearner("cuda")
        model.strategy = Strategy("cuda")
        model.memory = Retention()
        model.launches = torch.zeros(len(SPAWNS), STEPS, 8).numpy()
        model.launches[:, :8, 0] = 1.
        previous = [p.detach().clone() for p in model.model.parameters()]
        skill = dict(area="kickoff", tier=2)
        practice = Practice(model, fields=4)
        try:
            result = practice.train(model, skill, 24, 0)
            self.assertEqual(result["updates"], 1)
            self.assertTrue(0 < result["rawDecisions"] <= result["decisions"] <= 4*90)
            self.assertTrue(any(not torch.equal(old, new) for old, new in zip(previous, model.model.parameters())))
            self.assertEqual(len(model.optimizer.state), 0)
            moments = practice.actor.optimizer.state_dict()
            self.assertTrue(moments["state"])
        finally:
            practice.close()
        resumed = Practice(model, state=moments, fields=4)
        try:
            self.assertIs(resumed.actor.model, model.model)
            self.assertTrue(all(int(row["step"].item()) == 1 for row in resumed.actor.optimizer.state.values()))
        finally:
            resumed.close()
