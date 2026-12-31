"""Tests for the full-speed practice observer and the learner it feeds."""
from collections import Counter
from dataclasses import replace
from io import BytesIO
from math import pi
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from arena import Controls
import match_coach as coach
import match_learn as learn
import match_rollout as rollout
from match_choices import choices, recorded_choice
from match_context import Context
from match_policy import INDEX, N, predict
from tests.match.neural_match_training_test import frame


def approach(d=1):
    f = frame()
    me = replace(f.me, team=(1-d)//2, boost=5, pos=(0, -2700*d, 17),
                 yaw=d*pi/2, vel=(0, d*850, 0))
    rival = replace(f.others[0], team=1-me.team, pos=(0, 4350*d, 17), vel=(0., 0., 0.))
    return replace(f, me=me, others=(rival,), velocity=(0., 0., 0.),
                   pads=((0., -2150*d, False, 0.), (0., -1370*d, True, 0.)))


def example(f, key="ground", kind="shot", action=Controls(), pad=None):
    return f, key, kind, None, action, None, None, pad


class Coach(unittest.TestCase):
    def test_same_routes_for_both_colors_and_real_pickup_required(self):
        for d in (1, -1):
            f = approach(d)
            obs, plan, _ = choices(f)
            self.assertEqual(len(obs.state), coach.INPUTS)
            self.assertEqual(plan.target("small_pads"), (0., -2150*d, 0.))
            self.assertEqual(plan.target("boost"), (0., -1370*d, 0.))
            self.assertEqual(obs.state[-12], 1.)
            self.assertEqual(obs.state[-6], 1.)
            np.testing.assert_array_equal(obs.state[-12:], choices(approach())[0].state[-12:])
            for y, expected in ((-1370*d, True), (-2150*d, False)):
                row = coach.encode(example(f, "boost", "boost", pad=(0., y)), None)
                self.assertEqual(row is not None, expected)
            self.assertIsNone(recorded_choice(replace(f, kickoff=True), None, "kickoff"))

    def test_skip_stolen_pad_and_protect_urgent_challenge(self):
        f = approach()
        for changed in (replace(f, pads=((0., -1370., True, 7.),)),
                        replace(f, ball=(0., -2150., 93.)),
                        replace(f, ball=(0., -2800., 93.), velocity=(0., -1800., 0.)),
                        replace(f, me=replace(f.me, boost=88.))):
            obs, plan, _ = choices(changed)
            self.assertIsNone(plan.target("boost"))
            self.assertLess(obs.bias[INDEX["boost"]], -100)
            self.assertFalse(obs.state[-12:].any())

    def test_interrupt_pad_approach_when_collected_or_taken(self):
        f = approach()
        with patch("match_skills.Skills") as skills:
            motor = skills.return_value
            motor.observe.side_effect = lambda scene: Context().observe(scene)
            motor.leap = motor.sequence = None
            seat = rollout.Seat(Path(), learn.export(learn.frozen(learn.network())), None)
            for updated in (replace(f, me=replace(f.me, boost=95.)),
                            replace(f, pads=((0., -1370., True, 9.),))):
                seat.key, seat.previous, seat.left = "boost", f, 3
                seat.destination = (0., -1370., 0.)
                counts = Counter()
                seat.drive(updated, counts, Counter())
                self.assertEqual(counts["decisions"], 1)
                self.assertNotEqual(seat.key, "boost")

    def test_observe_full_speed_practice_only(self):
        w = learn.export(learn.frozen(learn.network()))
        with patch("match_skills.Skills") as skills, patch("match_rollout.Demonstrations") as obs, \
                patch("match_opponents.opponent", return_value=rollout.Opponent("rush")):
            m = skills.return_value
            m.leap = m.sequence = None
            m.observe.side_effect = lambda f: Context().observe(f)
            m.act.return_value = m.refine.return_value = Controls(throttle=1.)
            for name, training in (("Nexto", False), ("Nexto delay 6", True), ("rush", True),
                                   ("Nexto", True)):
                game = rollout.play(Path(), w, name, 1, 1, "midfield", 79, 1, training)
                self.assertEqual("demonstrations" in game, training and name == "Nexto")
            obs.assert_called_once_with(0)
            self.assertGreater(obs.return_value.step.call_count, 0)
            obs.return_value.finish.assert_called_once()

    def test_controls_require_matching_motor_and_reachable_residual(self):
        m = Mock()
        m.act.return_value = Controls(throttle=.5, steer=-.25)
        row = coach.encode(example(frame(), action=Controls(throttle=.76, steer=-.33)), m)
        np.testing.assert_allclose(row[coach.PEDAL:], [.5, -.5, 1., 1.])
        for act in (Controls(throttle=.5, jump=True), Controls(throttle=-1, steer=1)):
            row = coach.encode(example(frame(), action=act), m)
            self.assertFalse(row[coach.USE_PEDAL:].any())
        self.assertIsNone(coach.encode(example(replace(frame(), kickoff=True)), m))
        self.assertIsNone(coach.encode(example(frame(), "pass_play", "pass"), m))

    def test_bounded_checkpoint_and_deterministic_resume(self):
        pool = coach.Coaching(100)
        self.assertIsNone(pool.sample(1))
        ex = example(frame())
        with patch("match_coach.encode", return_value=coach.encode(ex, None)):
            pool.collect([ex]*(coach.CAPACITY+1), None)
        self.assertEqual(pool.count, coach.CAPACITY)
        self.assertEqual(pool.sample(101).shape, (64, coach.SIZE))
        stream = BytesIO()
        torch.save(pool.state(), stream)
        stream.seek(0)
        data = torch.load(stream, weights_only=True)
        restored = coach.Coaching(101, data)
        self.assertEqual(pool.metrics(), restored.metrics())
        np.testing.assert_array_equal(pool.sample(102), restored.sample(102))
        with self.assertRaises(ValueError):
            coach.Coaching(101, dict(data, rows=data["rows"][:-1]))

    def test_ignore_fixed_orders_but_keep_learnable_execution(self):
        bias = torch.tensor([[0., -1e4], [0., 0.], [0., 0.]])
        adv = torch.tensor([900., 1., 3.])
        centered, weight = learn.actor_targets(adv, bias)
        torch.testing.assert_close(centered[1:], torch.tensor([-1., 1.]))
        torch.testing.assert_close(weight, torch.tensor([0., .5, .5]))
        motor = torch.tensor([[1], [0], [0]])
        self.assertGreater(learn.actor_targets(adv, bias, motor)[1][0], 0)
        self.assertEqual(float(learn.actor_targets(adv[:1], bias[:1])[1].sum()), 0.)

    def test_legacy_optimizer_and_route_gradients(self):
        old = learn.network()
        del old.touch
        del old.motion
        del old.routes
        opt = torch.optim.AdamW(old.parameters())
        obs = choices(approach())[0]
        x = torch.from_numpy(obs.state)
        old(x[:-12]).sum().backward()
        opt.step()
        model = learn.network()
        fresh = torch.optim.AdamW(model.parameters())
        learn.restore(model, fresh, dict(format=5, model=learn.frozen(old), optimizer=opt.state_dict()))
        torch.testing.assert_close(model(x), old(x[:-12]))
        self.assertEqual(fresh.state[model[0].weight]["step"], 1)
        self.assertFalse(model.routes.weight.any())
        ex = example(approach(), "boost", "boost", pad=(0., -1370.))
        rows = torch.tensor(coach.encode(ex, None)).unsqueeze(0)
        loss = coach.demonstration_loss(model, rows)
        loss.backward()
        self.assertLess(model[4].bias.grad[INDEX["boost"]], 0)
        self.assertEqual(model[4].bias.grad[INDEX["kickoff"]], 0)
        self.assertGreater(model.routes.weight.grad.abs().sum(), 0)
        fresh.step()
        out = model(x).detach().numpy()
        logits, val = predict(learn.export(learn.frozen(model)), obs)
        np.testing.assert_allclose(logits, out[:N]+obs.bias, atol=1e-5)
        self.assertAlmostEqual(val, out[N], places=5)
