"""Check captured replay labels against the original three-stage computation."""
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

import league_design_targets as design
from league_imitation import _targets
from league_inverse import Inverse, _models
from league_reconstruction import reconstruct
from tests.league.neural_league_reconstruction_test import _controls
from tests.league.neural_league_replay_features_test import game


@torch.no_grad()
def teacher(device, bias=.15):
    # A known, frozen prediction makes a stale graph easy to detect.
    models = _models()
    for net in models:
        for param in net.parameters():
            param.zero_()
        net[-1].bias.fill_(bias)
    return Inverse(models, dict(validation=1100, accepted=[1000]*3, mae=[.01]*3, p95=[.03]*3), device)


def flight(mode, n, device):
    rows = torch.from_numpy(game(mode, n)[0])
    cars = rows[:, 16:].view(n, -1, 21)
    cars[-50:] = 0.
    cars[-50:, :, 9] = 1.
    cars[-50:, :, 1] = 1800.
    cars[-50:, :, 2] = 17.
    # End with both a fast and a slow coast. A held dodge started over a
    # second earlier. No repeated final flag may restart its torque window.
    cars[-50:, :2, 20] = 1.
    cars[-3:, :2, 1] = torch.tensor([-1000., 1000.])
    cars[-3:, :2, 2] = 800.
    cars[-3:, :2, 3] = torch.tensor([900., 200.])
    cars[-1, :2, 0] = cars[-1, :2, 3]/15.
    cars[-1, :2, 2] -= 650*36/120**2
    cars[-1, :2, 5] = -650/15
    return rows.to(device)


def original(rows, inverse):
    actions, future, plays = _targets(rows)
    actions = reconstruct(rows, actions)
    return (inverse.apply(rows, actions) if inverse else actions), future, plays


class DesignTargetTests(TestCase):
    def test_cpu_transfer_preserves_jump_alignment_and_air_controls(self):
        rows, _ = _controls()
        for inverse in (None, teacher("cpu")):
            for sample in (rows, flight(3, 701, "cpu")):
                expected = original(sample, inverse)
                actual = design.targets(sample, inverse)
                torch.testing.assert_close(actual, expected, equal_nan=True, atol=0, rtol=0)

    def test_analytic_and_learned_flight_share_only_the_current_packets_masks(self):
        inverse = teacher("cpu")
        rows = flight(1, 600, "cpu")
        # Alternating a near-ball hit with free flight must invalidate the
        # estimates immediately, without repeating either scan per game.
        with (patch("league_inverse._clear", side_effect=AssertionError),
              patch("league_inverse._flight_mask", side_effect=AssertionError)):
            for y in (0., 1000., 0.):
                rows[-2, 8:10] = torch.tensor([y, 800.])
                result = design.targets(rows, inverse)[0]
                self.assertEqual(result[-3, 1, 2:5].isfinite().all().item(), y == 0.)

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_captured_graph_has_no_cross_game_or_terminal_padding_effect(self):
        with patch.object(design, "_GRAPHS", {}):
            inverse = teacher("cuda")
            for mode in (1, 2, 3):
                prior, expected = None, None
                for n in (9221, 712, 903):
                    rows = flight(mode, n, "cuda")
                    ref = original(rows, inverse)
                    result = design.targets(rows, inverse)
                    self.assertIsNotNone(design._GRAPHS[rows.device, rows.shape[1]])
                    torch.testing.assert_close(result, ref, equal_nan=True)
                    self.assertTrue((result[0][-3, 0, 2:5] == 0).all())
                    self.assertTrue((result[0][-3, 1, 2:5] == .15).all())
                    self.assertTrue(result[0][-1, :, 6].isnan().all())
                    if prior is not None:
                        torch.testing.assert_close(prior, expected, equal_nan=True)
                    prior, expected = result, ref
            self.assertEqual(len(design._GRAPHS), 3)

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_replacing_ensemble_or_closing_gate_cannot_reuse_previous_predictions(self):
        with patch.object(design, "_GRAPHS", {}):
            rows = flight(1, 915, "cuda")
            inverse = teacher("cuda", -.25)
            design.targets(rows, teacher("cuda"))
            current = design.targets(rows, inverse)[0]
            self.assertTrue((current[-3, 1, 2:5] == -.25).all())
            inverse.enabled = False
            blocked = design.targets(rows, inverse)[0]
            self.assertTrue(blocked[-3, 1, 2:5].isnan().all())

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_low_memory_fallback_matches_original_with_missing_inputs(self):
        rows = flight(2, 473, "cuda")
        rows[17:21, 33] = torch.nan
        inverse = teacher("cuda")
        with patch.object(design, "_GRAPHS", {}), patch("torch.cuda.mem_get_info", return_value=(0, 0)):
            result = design.targets(rows, inverse)
            torch.testing.assert_close(result, original(rows, inverse), equal_nan=True)
            self.assertFalse(design._GRAPHS)

    @skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_unsupported_capture_falls_back_without_retrying_on_every_replay(self):
        rows = flight(1, 937, "cuda")
        expected = original(rows, None)
        with (patch.object(design, "_GRAPHS", {}),
              patch("torch.cuda.mem_get_info", return_value=(8*2**30, 16*2**30)),
              patch.object(design._Graph, "__init__", side_effect=RuntimeError) as capture):
            for _ in range(2):
                torch.testing.assert_close(design.targets(rows), expected, equal_nan=True)
            capture.assert_called_once()
