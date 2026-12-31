from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from academy_audit import starts
from academy_decisions import Decisions
from academy_episode import _start, episode, episodes_batch
from academy_feedback import measures
from academy_mechanics import Instruction, _upgrade, controls
from academy_suite import curriculum
from tests.academy.neural_academy_approach_test import FINAL, untrained

from academy_metrics import Precision
from academy_pogo import _flight, plan
from arena import Controls
from neural_freestyle import reset
from simulation import Simulation


class PogoInstructorTests(TestCase):
    def fly(self, sim, slot, seed, level, variant, unpowered=False):
        sim.fresh_cars()
        drill = reset(sim, len(sim._cars)//2, slot, "pogo", Random(seed), level, academy=True)
        before = sim.neural_frame(slot)
        metric = Precision("pogo", before)
        controls = [Controls()] * len(sim._cars)
        for action in plan(before, variant):
            controls[slot] = replace(action, boost=False) if unpowered else action
            done = sim.step_neural(*controls)
            after = sim.neural_frame(slot)
            metric.observe(before, after, controls[slot])
            _, ok = drill.step(sim, before, after, controls[slot], done)
            if ok:
                self.assertTrue(drill.bounced)
                self.assertGreater(drill.burn, 3)
                self.assertGreater(after.me.pos[2], 190)
                self.assertGreater(after.me.vel[2], 0)
                self.assertLess(abs(after.me.roll), .9)
                return metric.error()
            if drill.closed:
                break
            before = after
        return None

    def test_timing_follows_descent_on_both_teams(self):
        sim = Simulation(42, 3)
        for slot in (4, 5):
            precise = 0
            for seed in range(9):
                for variant in range(3):
                    error = self.fly(sim, slot, seed, (.7, .85, 1.)[seed % 3], variant)
                    if error is not None and error <= 2:
                        precise += 1
                        break
            self.assertGreaterEqual(precise, 7)
            self.assertIsNone(self.fly(sim, slot, 0, 1., 0, unpowered=True))

    def test_pickup_during_recovery_does_not_shift_the_exit_measurement(self):
        case = list(starts("pogo", 7, 2026122792, 108))[67][1]
        sim, drill, _ = _start(*case)
        before = sim.neural_frame(0)
        entry = [Controls(pitch=-.5*sign, roll=.5*sign) for sign in (1, -1) for _ in range(3)]
        predicted, actions = _flight(before, entry, 3, -.75)
        precision = Precision("pogo", before)
        picked_up = False
        for tick, command in enumerate(actions, 1):
            done = sim.step_neural(command, *[Controls()]*(len(sim._cars)-1))
            after = sim.neural_frame(0)
            picked_up |= after.me.boost > before.me.boost
            precision.observe(before, after, command)
            _, success = drill.step(sim, before, after, command, done)
            if success:
                break
            before = after
        self.assertTrue(success and picked_up)
        self.assertEqual(tick, len(actions))
        self.assertAlmostEqual(abs(predicted), precision.error(), places=2)
        self.assertGreater(precision.error(), 2.)

    def test_verified_rebounds_transfer_without_instructor_or_a_free_jump(self):
        key = "pogo"
        skill = curriculum(key)
        guide = Instruction(7, 2., 3)
        demos = [guide.demonstrate(a) for _, a in starts(key, 7, 2026122791, 54)]
        player = untrained()
        legacy = {k: v for k, v in player.state_dict().items() if not k.startswith("pogo_aim.")}
        player.load_state_dict(_upgrade(legacy))
        bank = player.pogo_aim
        bank.fit(key, [dict(row, success=False) for row in demos], skill, FINAL)
        bank.fit(key, [dict(row, proposals=4, instructorAttempt=1) for row in demos], skill, FINAL)
        self.assertEqual(int(bank.examples[0]), 0)
        bank.fit(key, demos + demos, skill, FINAL)
        self.assertTrue(24 <= int(bank.examples[0]) <= len(demos))
        frozen = untrained()
        frozen.load_state_dict(player.state_dict())
        args = [a for _, a in starts(key, 7, 2026122792, 27)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Teacher in assessment")), \
             patch("academy_pogo.plan", side_effect=AssertionError("Used instructor plan")):
            rows = episodes_batch(args, Decisions(frozen, args), diagnose=True)
            self.assertGreaterEqual(measures(skill, FINAL, rows)[0]["passed"], 26)
            case, row = next((a, r) for a, r in zip(args, rows) if r["success"] and r["error"] <= 2.)
            np.testing.assert_array_equal(row["actions"], episode(*case, controls(frozen))["actions"])
            self.assertFalse(np.any(row["actions"][:, 5]))
            rise = np.flatnonzero(row["states"][:, 24] > 0)[0]
            boost = np.flatnonzero(row["actions"][:, 6])[0]
            self.assertGreaterEqual(boost, rise)
            for axis in (2, 6):
                # Keep all other controls identical. Omitting the rotation
                # or post-bounce boost cannot complete a powered pogo.
                actions = row["actions"].copy()
                actions[:, axis] = 1. if axis == 2 else 0.
                stream = iter(actions)
                idle = np.array([1., 1., 1., 1., 1., 0., 0., 0.])
                self.assertFalse(episode(*case, act=lambda _: next(stream, idle)[None])["success"])
        for name, value in bank.state_dict().items():
            self.assertTrue(torch.equal(value, frozen.pogo_aim.state_dict()[name]))
