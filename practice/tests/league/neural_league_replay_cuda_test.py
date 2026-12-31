"""CUDA parity and optimizer safety checks with local synthetic recordings."""
from copy import deepcopy
import io
import unittest
from unittest.mock import patch

import torch

import league_imitation as imitation
from match_freedom import DirectLearner
from tests.league.neural_league_replay_features_test import game


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class ReplayCudaTests(unittest.TestCase):
    @torch.no_grad()
    def test_targets_are_not_contaminated_by_padding_or_other_games(self):
        for size in (1, 2, 3):
            rows, _ = game(size, 1057)
            first = torch.tensor(rows, device="cuda")
            last = first[:781].clone()
            last[-3:] = last[-3]
            last[-3:, 0] = first[-3:, 0]
            # No history after a terminal event, even where the last state repeats.
            last[-1, 35] = 1.
            expected = imitation._targets(first)
            result = imitation.targets(first)
            self.assertIsNotNone(imitation._TARGETS[first.device, first.shape[1]])
            for rows in (last, first[:256], first):
                for a, b in zip(imitation.targets(rows), imitation._targets(rows)):
                    torch.testing.assert_close(a, b, equal_nan=True)
            for a, b in zip(result, expected):
                torch.testing.assert_close(a, b, equal_nan=True)

    def test_training_preserves_steps_padding_rate_and_restore(self):
        driver = DirectLearner("cuda")
        fast = imitation.Imitation(driver)
        reference = deepcopy(fast)
        # Use identical commands so differences come from numerical execution
        # rather than drawing different random history augmentation.
        with patch.object(imitation, "perturb_history", lambda *args, **kwargs: None):
            for size, n, rate in [(3, 751, .00025), (1, 111, .00004), (2, 99, .000012)]:
                lesson = imitation.lesson(game(size, n)[0], "ssl", "cuda")
                fast.optimizer.param_groups[0]["lr"] = rate
                reference.optimizer.param_groups[0]["lr"] = rate
                # First support an older checkpoint with its moments on the
                # ordinary Adam path, then resume from the captured path.
                if n == 751:
                    with patch("torch.cuda.mem_get_info", return_value=(0, 0)):
                        fast.fit(lesson, 1)
                    reference = deepcopy(fast)
                torch.cuda.manual_seed(135)
                # Eager comparison uses the identical batch ordering. Ignore
                # warmup draws and history permutations in this equality test.
                def ordered(n, device=None, out=None):
                    if out is not None:
                        out.copy_(torch.arange(n, device=out.device))
                        return out
                    return torch.arange(n, device=device)
                with patch.object(torch, "randperm", ordered):
                    with patch("torch.cuda.mem_get_info", return_value=(0, 0)):
                        count = reference.fit(lesson, 2)
                    self.assertEqual(fast.fit(lesson, 2), count)
                    self.assertIsNotNone(fast.fast)
                for a, b in zip(fast.params, reference.params):
                    torch.testing.assert_close(a, b, rtol=.0001, atol=.000002)
                    self.assertEqual(fast.optimizer.state[a]["step"].item(),
                                     reference.optimizer.state[b]["step"].item())
                    self.assertTrue(fast.optimizer.state[a]["step"].is_cuda)
                    a.grad = torch.ones_like(a)  # another optimizer may replace gradients
                if n == 111:
                    f = io.BytesIO()
                    torch.save(fast.state(), f)
                    f.seek(0)
                    fast = imitation.Imitation(driver, torch.load(f, weights_only=True, map_location="cpu"))

    def test_bad_gradient_skips_every_subsequent_update(self):
        model = imitation.Imitation(DirectLearner("cuda"))
        data = imitation.lesson(game(1, 90)[0], "pro", "cuda")
        model.fit(data, 1)
        before = deepcopy(model.optimizer.state_dict())
        params = [p.detach().clone() for p in model.params]
        data.x.fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            model.fit(data, 2)
        for p, prev in zip(model.params, params):
            self.assertTrue(torch.equal(p, prev))
        for i, state in model.optimizer.state_dict()["state"].items():
            for k, v in state.items():
                self.assertTrue(torch.equal(v, before["state"][i][k]))
