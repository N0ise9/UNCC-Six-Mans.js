"""Joint policy gradients, migration and controller application."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from arena import Controls
from match_execution import AXES, SIGMA, STEER, PACE, PITCH, ROLL, TIMING, axes, draw, adjust
from match_learn import network, export, frozen, restore, update, teaching_examples
from match_plans import plan
from match_policy import decide, INDEX, read
from tests.match.neural_match_training_test import frame


class Execution(unittest.TestCase):
    def test_motion_migration_preserves_coached_motor_and_optimizer(self):
        old = network()
        del old.touch
        del old.motion
        opt = torch.optim.AdamW(old.parameters())
        f = frame()
        state = read(f)
        inputs = (torch.from_numpy(state.state), torch.tensor(INDEX["ground"]),
                  torch.from_numpy(plan(f, state).features))
        old(*inputs)[1].sum().backward()
        opt.step()
        data = dict(format=6, model=frozen(old), optimizer=opt.state_dict())
        m = network()
        fresh = torch.optim.AdamW(m.parameters())
        restore(m, fresh, data)
        self.assertEqual(len(export(data["model"])), 12)
        self.assertEqual(len(export(frozen(m))), 14)
        self.assertTrue(torch.equal(old(*inputs)[1], m(*inputs)[1]))
        torch.testing.assert_close(opt.state[old.execution.weight]["exp_avg"],
                                   fresh.state[m.execution.weight]["exp_avg"])
        m(*inputs)[1].sum().backward()
        fresh.step()
        self.assertGreater(m.motion.weight.count_nonzero(), 0)

    def test_lanes_migrate_and_train_from_visible_replay_inputs(self):
        from match_rotation import SIGNALS
        old = network()
        del old.touch
        del old.motion
        del old.routes
        del old.lanes
        optimizer = torch.optim.AdamW(old.parameters())
        f = frame()
        obs = read(f)
        state = np.concatenate((obs.state, np.zeros(SIGNALS, np.float32)))
        old(torch.from_numpy(state)).sum().backward()
        optimizer.step()
        saved = dict(model=frozen(old), optimizer=optimizer.state_dict(), format=4)
        model = network()
        opt = torch.optim.AdamW(model.parameters())
        restore(model, opt, saved)
        self.assertEqual(len(export(saved["model"])), 10)
        self.assertNotIn(model.lanes.weight, opt.state)
        self.assertTrue(torch.equal(optimizer.state[old.rotation.weight]["exp_avg"],
                                    opt.state[model.rotation.weight]["exp_avg"]))
        x, ids, _ = teaching_examples([(f, "ground", 1.)])
        row = replace(obs, state=x[0])
        np.testing.assert_array_equal(x[0][:len(state)], state)
        np.testing.assert_array_equal(x[0][len(state):len(state)+32], plan(f, obs).features)
        before = decide(export(saved["model"]), replace(obs, state=state))
        self.assertEqual(before[:3], decide(export(frozen(model)), row)[:3])
        opt.zero_grad(set_to_none=True)
        model(torch.from_numpy(x[0]))[ids[0]].backward()
        opt.step()
        self.assertGreater(model.lanes.weight.count_nonzero().item(), 0)
        action, _, value, _ = decide(export(frozen(model)), row)
        output = model(torch.from_numpy(x[0])).detach().numpy()
        self.assertAlmostEqual(value, output[-1], places=5)
        self.assertEqual(action, int(np.argmax(output[:-1]+row.bias)))

    def test_legacy_field_optimizer_migration(self):
        m = network()
        del m.touch
        del m.motion
        del m.routes
        del m.lanes
        del m.rotation
        del m.execution
        opt = torch.optim.AdamW(m.parameters(), lr=.00045)
        obs = read(frame())
        m(torch.from_numpy(obs.state)).sum().backward()
        opt.step()
        saved = dict(model=frozen(m), optimizer=opt.state_dict(), format=2)
        new = network()
        optimizer = torch.optim.AdamW(new.parameters())
        restore(new, optimizer, saved)
        self.assertEqual(len(export(saved["model"])), 7)
        self.assertEqual(len(export(frozen(new))), 14)
        self.assertTrue(torch.equal(new.field.weight, m.field.weight))
        self.assertTrue(torch.equal(opt.state[m.field.weight]["exp_avg"],
                                    optimizer.state[new.field.weight]["exp_avg"]))
        self.assertNotIn(new.execution.weight, optimizer.state)
        self.assertEqual(new.execution.weight.count_nonzero().item(), 0)
        self.assertEqual(new.execution.bias.count_nonzero().item(), 0)
        self.assertEqual(len(saved["optimizer"]["param_groups"][0]["params"]), 7)

    def test_previous_actor_migrates_without_changing_frozen_choices(self):
        from match_rotation import SIGNALS
        old = network()
        del old.touch
        del old.motion
        del old.routes
        del old.lanes
        del old.rotation
        optimizer = torch.optim.AdamW(old.parameters())
        f = frame()
        obs = read(f)
        actor, command = old(torch.from_numpy(obs.state), torch.tensor(INDEX["ground"]),
                             torch.from_numpy(plan(f, obs).features))
        (actor.sum()+command.sum()).backward()
        optimizer.step()
        data = dict(model=frozen(old), optimizer=optimizer.state_dict(), format=3)
        new = network()
        opt = torch.optim.AdamW(new.parameters())
        restore(new, opt, data)
        self.assertEqual(len(export(data["model"])), 9)
        self.assertTrue(torch.equal(optimizer.state[old.execution.weight]["exp_avg"],
                                    opt.state[new.execution.weight]["exp_avg"]))
        self.assertNotIn(new.rotation.weight, opt.state)
        self.assertFalse(new.rotation.weight.count_nonzero())
        row = replace(obs, state=np.concatenate((obs.state, np.ones(SIGNALS, np.float32))))
        before = decide(export(data["model"]), obs)
        after = decide(export(frozen(new)), row)
        self.assertEqual(before[:3], after[:3])
        np.testing.assert_array_equal(before[-1], after[-1])
        with torch.no_grad():
            new.rotation.weight.uniform_(-.1, .1)
        result = decide(export(frozen(new)), row)
        self.assertNotEqual(before[2], result[2])
        self.assertAlmostEqual(result[2], float(new(torch.from_numpy(row.state)).detach()[-1]), places=5)
        self.assertEqual(before[:3], decide(export(data["model"]), obs)[:3])

    def test_worker_actor_matches_trainer_and_sampling_log(self):
        m = network()
        with torch.no_grad():
            m.execution.weight.uniform_(-.1, .1)
            m.execution.bias.uniform_(-.1, .1)
            m.motion.weight.uniform_(-.1, .1)
        f = frame()
        state = read(f)
        options = plan(f, state)
        w = export(frozen(m))
        i = INDEX["power_shot"]
        hidden = decide(w, state)[3]
        valid = axes(f, "power_shot")
        _, predicted = m(torch.from_numpy(state.state), torch.tensor(i),
                         torch.from_numpy(options.features))
        mean = predicted.detach().numpy()
        actual, record = draw(w, hidden, options.features, i, valid, None, state.state)
        self.assertIsNone(record)
        np.testing.assert_allclose(actual, np.tanh(mean)*valid, atol=1.e-6)
        rng = np.random.default_rng(527)
        noisy, (sample, mask, lp, _) = draw(w, hidden, options.features, i, valid, rng, state.state)
        self.assertNotEqual(noisy, actual)
        self.assertAlmostEqual(lp, -.5*((sample-mean)**2*mask).sum()/SIGMA**2, places=5)
        self.assertFalse(mask[PITCH])
        self.assertTrue(mask[TIMING])
        self.assertFalse(axes(replace(f, kickoff=True), "kickoff").any())

    def test_reward_teaches_correct_signed_steer_with_other_axes_masked(self):
        # Identical observations and skill. Only steering and outcome differ.
        m = network()
        opt = torch.optim.AdamW(m.parameters(), lr=.00045)
        f = frame()
        obs = read(f)
        choices = plan(f, obs)
        w = export(frozen(m))
        i, lp, v, hidden = decide(w, obs)
        mask = np.zeros(AXES, np.float32)
        mask[STEER] = 1.
        paths = []
        for sign in (-1, 1):
            move = (mask*sign*SIGMA, mask, -.5, choices.features)
            paths.append([[obs.state, obs.bias, i, lp, v, float(sign), 4, move]])
        stats = update(m, opt, paths, [], epochs=1)
        self.assertEqual(stats["executionSamples"], 2)
        self.assertEqual(stats["clippedFraction"], 0.)
        self.assertGreater(m.execution.bias[STEER], 0)
        self.assertEqual(m.execution.weight[PACE].count_nonzero().item(), 0)
        command, _ = draw(export(frozen(m)), hidden, choices.features, i, mask, None, obs.state)
        self.assertGreater(adjust(f, Controls(), command).steer, 0.)
        self.assertEqual(float(w[8][STEER]), 0.)

    def test_control_bounds_and_protected_buttons(self):
        f = frame()
        c = Controls(.65, .99, .99, -.99, .99, False, True, True)
        delta = [1.] * AXES
        delta[PACE] = -1.
        action = adjust(f, c, delta)
        self.assertEqual(action.steer, 1.)
        self.assertFalse(action.boost)
        self.assertTrue(action.handbrake)
        self.assertEqual(adjust(f, replace(c, jump=True), delta), replace(c, jump=True))
        self.assertEqual(adjust(replace(f, kickoff=True), c, delta), c)
        air = replace(f, me=replace(f.me, grounded=False))
        mask = axes(air, "aerial")
        self.assertTrue(mask[PITCH] and mask[ROLL])
        self.assertFalse(mask[STEER] or mask[TIMING])
        action = adjust(air, c, delta)
        self.assertEqual(action.pitch, 1.)
        self.assertEqual(action.roll, 1.)
        self.assertGreater(action.yaw, c.yaw)


if __name__ == "__main__":
    unittest.main()
