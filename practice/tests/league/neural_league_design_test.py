"""Compatibility checks for candidate training, independent exams and LAN."""
from unittest import TestCase, skipUnless

import numpy as np
import torch

import league_design as design
import league_design_cpu as cpu
from match_freedom import INPUTS, PRESSES, SHAPES, _parameters
from league_replay_features import encode
from tests.league.neural_league_replay_features_test import game


def samples(n=16):
    g = torch.Generator().manual_seed(968)
    x = torch.randn(n, INPUTS, generator=g)*.4
    x[:, -8:] = 0.
    x[:, cpu.ENTITIES[1:, cpu.PRESENT]] = 1.
    x[:, cpu.ENTITIES[1:, cpu.DEMO]] = 0.
    h = torch.randn(n, 6, 32, generator=g)
    h[:, :, -1] = 1.
    h[:, :2] = 0.
    return x, h


class LeagueDesign(TestCase):
    def test_motion_excludes_previous_buttons_and_identifies_valid_idle(self):
        x, _ = samples()
        history = design.motion(x.view(4, 4, INPUTS))
        self.assertEqual(history.shape, (4, 4, 32))
        self.assertTrue(history[..., -1].eq(1).all())
        self.assertFalse(design.motion(x*0)[..., :-1].any())
        x[:, -17:] = 2.
        torch.testing.assert_close(history.view(-1, 32), design.motion(x))
        expected = np.stack([cpu.motion(row) for row in x.numpy()])
        np.testing.assert_array_equal(expected, history.reshape(-1, 32).numpy())

    def test_all_designs_train_without_cross_seat_memory(self):
        x, history = samples()
        y = torch.linspace(-1, 1, len(x)*14).view(len(x), -1)
        for name in design.NAMES:
            with self.subTest(name=name):
                model = design.Policy(name)
                raw, h = model(x, history)
                self.assertEqual(h.shape, (len(x), model.width))
                order = torch.arange(len(x)-1, -1, -1)
                torch.testing.assert_close(model(x[order], history[order])[0], raw[order])
                shift = _parameters(raw, torch.tanh)[2]
                buttons = shift+torch.tensor(PRESSES) >= 0
                torch.testing.assert_close(model.actions(h, buttons), raw[:, :5])
                torch.testing.assert_close(model.analog(h, raw, buttons), raw[:, :5])
                (raw-y).square().mean().backward()
                for k, p in model.named_parameters():
                    self.assertTrue(p.grad is not None and p.grad.isfinite().all(), k)
                    self.assertGreater(p.grad.abs().sum(), 0., k)
                # A second pass on the critic alone cannot move the driver.
                model.zero_grad(set_to_none=True)
                model(x, history)[0][:, 13].sum().backward()
                for k, p in model.named_parameters():
                    if not k.startswith("critic."):
                        self.assertTrue(p.grad is None or p.grad.abs().sum() == 0., k)

    def test_seat_attention_masks_missing_and_demolished_car_with_role_symmetry(self):
        x, history = samples()
        model = design.Policy("attention")
        high, low = cpu.ENTITIES[1], cpu.ENTITIES[2]
        result = model(x, history)[0]
        swapped = x.clone()
        swapped[:, high], swapped[:, low] = x[:, low], x[:, high]
        torch.testing.assert_close(result, model(swapped, history)[0])
        # A presence change of any of the other cars should be visible.
        for slot in cpu.ENTITIES[1:]:
            absent = x.clone()
            absent[:, slot[cpu.PRESENT]] = 0.
            empty = model(absent, history)[0]
            self.assertFalse(torch.allclose(result, empty))
            absent[:, slot] = 0.
            torch.testing.assert_close(empty, model(absent, history)[0])
            gone = x.clone()
            gone[:, slot[cpu.DEMO]] = 1.
            torch.testing.assert_close(empty, model(gone, history)[0])
        # Empty opponent rosters leave the ball, so softmax remains finite.
        x[:, cpu.ENTITIES[1:].ravel()] = 0.
        self.assertTrue(model(x, history)[0].isfinite().all())

    def test_every_motion_memory_is_causal_and_sensitive_to_order(self):
        x, history = samples()
        for name in design.NAMES:
            model = design.Policy(name)
            full = model(x, history)[0]
            reordered = history.clone()
            reordered[:, 2:] = history[:, 2:].flip(1)
            same = torch.allclose(full, model(x, reordered)[0])
            self.assertEqual(same, name not in design.TEMPORAL)
            history_with_garbage = history.clone()
            history_with_garbage[:, :2, :-1] = -500.
            torch.testing.assert_close(full, model(x, history_with_garbage)[0])
            # A different history for every other seat cannot alter mine.
            history_with_garbage[1:] = 0.
            torch.testing.assert_close(full[0], model(x, history_with_garbage)[0][0])

    @torch.no_grad()
    def test_joint_conditions_all_eight_combinations_with_precision(self):
        model = design.Policy("joint")
        x, history = samples(8)
        # Known offsets for all five axes. The latent controls are free to
        # take intermediate values before the final actuator limits.
        model.condition.weight.zero_()
        model.condition.bias.copy_(torch.arange(40)*.0073)
        model.actor.weight.zero_()
        model.actor.bias.zero_()
        raw, hidden = model(x, history)
        buttons = torch.arange(8)[:, None].bitwise_and(torch.tensor(cpu.BITS)) != 0
        expected = torch.arange(40).view(8, 5)*.0073
        torch.testing.assert_close(model.analog(hidden, raw, buttons), expected)
        for i in range(8):
            model.actor.bias[10:13].copy_(buttons[i].float()*10.-5.)
            policy = cpu.Policy(model.export())
            ctrl = policy(x[i].numpy(), history[i].numpy())
            np.testing.assert_allclose(ctrl[:5], expected[i].numpy(), atol=1e-7)
            torch.testing.assert_close(model(x, history)[0][i, :5], expected[i])

    def test_transfer_old_driver_releases_air_preserves_other_decisions(self):
        keys = ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias")
        state = {k: torch.randn(shape)*.1 for k, shape in zip(keys, SHAPES, strict=True)}
        state["4.bias"][2] = 30.
        model = design.Policy("baseline")
        design.warm_start(model, state)
        x, history = samples()
        raw = model(x, history)[0]
        old = x
        for layer in ("0", "2", "4"):
            old = old @ state[layer+".weight"].T + state[layer+".bias"]
            if layer != "4":
                old = old.tanh()
        self.assertTrue(raw[:, 2:5].eq(0).all())
        torch.testing.assert_close(raw[:, :2], old[:, :2])
        torch.testing.assert_close(raw[:, 5:13], old[:, 5:13])
        del state["4.bias"]
        with self.assertRaises(ValueError):
            design.warm_start(model, state)

    def test_invalid_exports_rejected_and_weights_frozen(self):
        model = design.Policy("motion")
        packet = model.export()
        loaded = cpu.Policy(packet)
        with torch.no_grad():
            model.actor.bias.add_(1.)
        self.assertTrue((loaded.w["actor.bias"] == 0.).all())
        for invalid in (None, {}, dict(packet, version=4), dict(packet, name="gru")):
            with self.assertRaises(ValueError):
                cpu.Policy(invalid)
        packet["weights"]["actor.bias"][0] = np.nan
        self.assertTrue((loaded.w["actor.bias"] == 0.).all())
        with self.assertRaises(ValueError):
            cpu.Policy(packet)
        with self.assertRaises(ValueError):
            design.Policy("unknown")

    @torch.no_grad()
    def parity(self, device):
        # Exercise real replay encoding for each mode, main and midpoint.
        x = torch.cat([encode(game(size)[0], "cpu")[:10, 0] for size in (1, 2, 3)])
        self.assertTrue(x[:, 193].any() and (x[:, 193] == 0).any())
        _, history = samples(len(x))
        for name in design.NAMES:
            with self.subTest(name=name, device=device):
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(32719)
                    model = design.Policy(name).to(device)
                raw, h = model(x.to(device), history.to(device))
                loaded = cpu.Policy(model.export())
                rows = [loaded.trace(obs, past) for obs, past in zip(x.numpy(), history.numpy(), strict=True)]
                first, second, out = map(np.stack, zip(*rows, strict=True))
                self.assertEqual(first.shape, second.shape)
                np.testing.assert_allclose(second, h.cpu().numpy(), atol=2e-5)
                np.testing.assert_allclose(out, raw.cpu().numpy(), atol=8e-6)

    def test_torch_numpy_parity(self):
        self.parity("cpu")

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_brain_captures_real_self_play_and_does_not_change_the_draw(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        import league_brain
        import league_design_sim as sim
        from league_design_lessons import Student
        from gpu_fields import LIBRARY
        if not LIBRARY.is_file():
            self.skipTest("Native simulator unavailable")
        f, cars = game(2, 160)
        cars[:, :, 0] = np.array([-1500, -1000, 1000, 1500])
        f[:, 4:6] = (1, 2)
        students = {n: Student(n, "cuda") for n in ("baseline", "joint")}
        initial = sim.starts(f, 8, 6, "cuda")
        practice = sim.Practice()
        try:
            with TemporaryDirectory() as folder:
                marker = league_brain.Trace(Path(folder), 110, 22)
                view = league_brain.DesignTrace(marker, "joint", 10, 1, 2)
                rng = torch.cuda.get_rng_state()
                rows, _ = practice.play(students, 2, initial, 620, 5, view)
                view.publish(students["joint"], rows)
                packet = json.loads((marker.folder/"brain-training.json").read_bytes())
                self.assertEqual((packet["side"], packet["leagueUpdate"], packet["architecture"]), (1, 22, "joint"))
                self.assertEqual(packet["frames"][0]["score"], [1, 2])
                self.assertEqual(len(packet["frames"]), 5)
                for sample, row in zip(packet["frames"], rows, strict=True):
                    self.assertEqual(len(sample["h1"]), 96)
                    self.assertAlmostEqual(sum(sample["credits"]), sample["reward"], places=4)
                    self.assertEqual(sample["action"], row.a[view.seat].clamp(-1, 1).tolist())
                    self.assertEqual(sample["cars"][0][0], 1)
                torch.cuda.set_rng_state(rng)
                replay, _ = practice.play(students, 2, initial, 620, 5)
                for left, right in zip(rows, replay, strict=True):
                    torch.testing.assert_close(left.a, right.a)
                    torch.testing.assert_close(left.earned, right.earned)
        finally:
            practice.close()

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_torch_cuda_parity(self):
        # In particular, do not silently round recurrent gates to TF32 when
        # comparing an export against the full-precision CPU controller.
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            self.parity("cuda")
