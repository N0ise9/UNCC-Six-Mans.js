"""Catches must respond to the actual crossing ball and sustain control."""
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from academy_catch import Catch
from academy_episode import episode, episodes_batch
from academy_feedback import measures
from academy_suite import curriculum
from arena import Controls
from neural_attacks import reset
from neural_features import OBJECTIVES
from simulation import Simulation


FINAL = dict(level=7, practiceRadius=2.)


class CatchTests(TestCase):
    def test_two_real_adjustments_without_forcing_large_errors(self):
        sim = Simulation(811)
        task = reset(sim, 1, 0, "catch", Random(7), 1.)
        frame = sim.neural_frame(0)
        x, y, _ = frame.me.pos
        before = replace(frame, me=replace(frame.me, vel=(0., 700., 0.)),
                         ball=(x, y+20, 149.), velocity=(0., 720., 0.))
        after = replace(before, time=.8, velocity=(0., 714., 0.))
        task.caught_at = 0.
        for command in (Controls(), Controls(steer=1.e-5)):
            task._catch(before, after, command, False)
        self.assertEqual(task.corrections, 0)
        # A six-unit correction when only 20 uu/s out of sync is useful.
        task._catch(before, after, Controls(throttle=.35), False)
        self.assertEqual(task.corrections, 1)
        # The same six-unit reduction from 80 uu/s is insufficient.
        task._catch(replace(before, velocity=(0., 780., 0.)),
                    replace(after, velocity=(0., 774., 0.)), Controls(throttle=.35), False)
        self.assertEqual(task.corrections, 1)

    def test_sustained_contact_requires_a_real_second_touch(self):
        sim = Simulation(811)
        task = reset(sim, 1, 0, "catch", Random(7), 1.)
        frame = sim.neural_frame(0)
        x, y, _ = frame.me.pos
        held = replace(frame, time=.8, ball=(x, y+20, 149.), velocity=frame.me.vel)
        task.caught_at = 0.
        task.corrections, task.matched = 2, 6
        self.assertFalse(task._catch(frame, held, Controls(), True)[1])
        # A separate rebound before the hold duration cannot win on its own.
        touch = replace(held, time=.66, touched=True)
        self.assertFalse(task._catch(frame, touch, Controls(), True)[1])
        self.assertFalse(task._catch(touch, held, Controls(), False)[1])
        self.assertTrue(task._catch(touch, held, Controls(), True)[1])

    def test_practice_fit_needs_qualified_evidence_and_transfers_without_teacher(self):
        model = Catch()
        skill = curriculum("catch")
        demos = [episode("catch", 1, i, i/26) for i in range(27)]
        self.assertGreaterEqual(measures(skill, FINAL, demos)[0]["passed"], 26)
        bad = [dict(demos[0], **change) for change in (
            dict(success=False), dict(error=2.1), dict(stability=.49), dict(efficiency=.49),
            dict(seconds=6.1), dict(proposals=2))]
        model.fit(bad, skill, FINAL)
        self.assertEqual(int(model.examples), 0)
        model.fit(demos, skill, FINAL)
        frozen = Catch()
        frozen.load_state_dict(model.state_dict())
        states = np.repeat(demos[0]["states"][:1], 3, axis=0)
        states[1, OBJECTIVES["catch"][1]] = 0
        states[2, 35] = 0
        actions = np.zeros((3, 8), dtype=np.float32)
        frozen.apply(states, actions)
        self.assertTrue(actions[0].any())
        self.assertFalse(actions[1:].any())

        def act(states, indices):
            commands = np.tile(np.array([1, 1, 1, 1, 1, 0, 0, 0], np.float32), (len(states), 1))
            frozen.apply(states, commands)
            return commands

        cases = [("catch", 1+i%3, 1985+i, i/8) for i in range(9)]
        with patch("academy_episode._Proposal", side_effect=AssertionError("Instructor in exam")):
            attempts = episodes_batch(cases, act, diagnose=True)
        self.assertEqual(measures(skill, FINAL, attempts)[0]["passed"], len(cases))
