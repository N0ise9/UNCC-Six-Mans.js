"""Check the GPU search equations on CPU and exercise a CUDA graph when available."""
from collections import Counter
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
import torch

from neural_features import INPUTS, WIDTH
from neural_model import Agent, log_probs
from neural_ppo import CudaGradients, Rollout, learn
from neural_practice import Practice, Starts, metrics, verified
from neural_search import PATHS, ROOTS, Search, curvature, eligible, evaluate, parameters, randomize


def approach():
    x = np.zeros(INPUTS, np.float32)
    x[9:12] = np.array([0, 950, 76]) / 5200
    x[18] = 1
    x[21] = 17 / 5200
    x[23] = 800 / 2300
    x[26] = x[30] = x[35] = x[37] = 1
    x[34] = .75
    x[WIDTH:] = x[:WIDTH]
    return x


class GroundSearchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_steering_curvature_is_positive_and_turn_rate_stays_physical(self):
        speed = torch.linspace(0, 2300, 100)
        curve = curvature(speed)
        self.assertTrue((curve > 0).all())
        self.assertTrue((curve.diff() < 0).all())
        self.assertLess((curve * speed).max().item(), 3)
        self.assertAlmostEqual(curvature(torch.tensor(1000.)).item(), .00235, places=5)

    def test_no_aerial_kickoff_sideways_wall_demo_race_or_nearby_teammate(self):
        rows = np.stack([approach() for _ in range(11)])
        rows[1, 35] = 0
        rows[2, 3] = 1
        rows[3, 22] = .65
        rows[4, 19] = .7
        rows[5, 36] = 1
        rows[6, 76+18] = 1
        rows[7, 38+18] = 1
        rows[8, 11] = .1
        rows[9, 20] = np.nan
        rows[10, 13] = -.65
        self.assertEqual(eligible(rows).tolist(), [True] + [False] * 10)

    def test_input_sampler_excludes_held_out_data_and_unsafe_states(self):
        data = Mock()
        bad = np.stack([approach()] * 4)
        bad[:, 3] = 1
        data.sample.return_value = (bad, None, None)
        rows = Starts().sample(bad, data)
        self.assertEqual(rows.shape, (ROOTS, INPUTS))
        self.assertTrue(eligible(rows).all())
        self.assertEqual(data.sample.call_args.kwargs, {"held": False})

    def test_gameplay_waits_for_distinct_real_observations_and_keeps_their_history(self):
        data = Mock()
        actual = np.stack([approach()] * ROOTS)
        actual[:, 1] = np.arange(ROOTS) / ROOTS
        actual[:, WIDTH + 1] = actual[:, 1] + .001
        half = ROOTS // 2
        first = actual[:half].copy()
        bad = actual[-1:].copy()
        bad[:, 3] = 1  # kickoff
        with patch("neural_practice.Simulation", side_effect=AssertionError("drill arena")), \
                patch("neural_practice.reset_skill", side_effect=AssertionError("drill fill")):
            starts = Starts(gameplay=True)
            data.sample.return_value = (np.concatenate((first, bad)), None, None)
            self.assertIsNone(starts.sample(first, data))
            first.fill(0)  # worker and replay arrays can be overwritten
            data.sample.return_value = (actual[half:-1], None, None)
            self.assertIsNone(starts.sample(bad, data))
            data.sample.return_value = None
            rows = starts.sample(actual[-1:], data)
            self.assertTrue(eligible(rows).all())
            np.testing.assert_array_equal(rows[rows[:, 1].argsort()], actual)
            self.assertTrue(all(c.kwargs == {"held": False} for c in data.sample.call_args_list))
            fresh = np.stack([approach()] * (9 * ROOTS))
            fresh[:, 0] = (1 + np.arange(len(fresh))) / len(fresh)
            rows = starts.sample(fresh, data)
            self.assertEqual(len(starts.bank), 8 * ROOTS)
            self.assertTrue((rows[:, 0] > 0).all())

    def test_gameplay_empty_bank_submits_no_gpu_work_or_verified_labels(self):
        with patch("neural_practice.Search") as search, patch("neural_practice.GroundVerifier"):
            practice = Practice(gameplay=True)
            data, actor = Mock(), Mock()
            data.sample.return_value = None
            practice.begin(actor, data)
            self.assertEqual(practice.finish(), (None, 0))
            self.assertFalse(metrics(Counter(), practice)["active"])
            search.return_value.begin.assert_not_called()
            search.return_value.finish.assert_not_called()
            actor.action_logits.assert_not_called()

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_gameplay_cuda_search_uses_training_clips_without_a_rollout(self):
        practice = Practice(gameplay=True)
        data = Mock()
        rows = np.stack([approach()] * ROOTS)
        rows[:, 9] = np.linspace(-.02, .02, ROOTS)
        data.sample.return_value = rows, None, None
        with patch("neural_practice.reset_skill", side_effect=AssertionError("drill fill")):
            practice.begin(Agent().cuda(), data)
            _, rounds = practice.finish()
        self.assertEqual(rounds, 1)
        self.assertTrue(metrics(Counter(), practice)["active"])
        np.testing.assert_array_equal(practice.rows[practice.rows[:, 9].argsort()], rows)

    def test_simulation_paths_match_under_reflection(self):
        torch.manual_seed(17)
        x = torch.tensor(approach()).repeat(2, 1)
        x[:, 9] = torch.tensor([300., -300.]) / 5200
        tails, noise = randomize(1, 64, 4, "cpu")
        tails = tails.repeat(1, 2, 1, 1, 1)
        tails[0, 1] = 1 - tails[0, 1]
        noise = noise.repeat(1, 2, 1, 1, 1)
        noise[2, 1] = -noise[2, 1]
        scores = evaluate(parameters(x), tails, noise).reshape(2, 3, 2)
        self.assertTrue(torch.isfinite(scores).all())
        torch.testing.assert_close(scores[0], scores[1].flip(0), atol=.002, rtol=.001)

    def test_only_verified_differences_reach_learning(self):
        rows = np.stack([approach()] * 6)
        rows[:, 0] = np.arange(6)
        scores = np.zeros((6, 6))
        scores[:, 2] = 2
        scores[0, 0] = 2.005  # marginal
        scores[1, 3] = 2.1
        scores[2, 4] = 2.2
        scores[3, 5] = np.nan
        scores[4, 4] = 2.3  # declined by verifier
        scores[5, 0] = 2.4
        checker = Mock()
        checker.verify.side_effect = lambda row, *_: row[0] != 4
        accepted, targets = verified(rows, scores, np.full(6, 2), checker)
        self.assertEqual(checker.verify.call_count, 4)
        self.assertEqual(accepted[:, 0].tolist(), [5, 2, 1])
        self.assertEqual(targets[:, [1, 6]].tolist(), [[0, -1], [2, -1], [-1, 1]])
        self.assertTrue((targets[:, [0, 2, 3, 4, 5, 7]] == -1).all())
        self.assertFalse(metrics(Counter(), None)["active"])

    def test_ground_verification_requires_one_isolated_change_to_a_forward_drive(self):
        practice = Practice.__new__(Practice)
        practice.rows = np.stack([approach()] * 6)
        practice.rows[:, 0] = np.arange(6)
        practice.controls = np.zeros((6, 8), np.int64)
        practice.controls[:, 0] = 2
        practice.controls[:, 1] = 1
        practice.controls[0, 0] = 0  # brake
        practice.controls[1, 0] = 1  # coast
        practice.controls[2, 5] = 1  # jump
        practice.controls[3, 7] = 1  # slide
        scores = np.zeros((6, 6))
        scores[:, 2] = 2.
        scores[:, 5] = 4.  # simultaneous steering and boost
        scores[:5, 4] = 3.  # steering alone works except on the last row
        practice.search = Mock(rounds=2)
        practice.search.finish.return_value = scores
        practice.verifier = Mock()
        (accepted, labels), rounds = practice.finish()
        self.assertEqual(rounds, 2)
        self.assertEqual(practice.verifier.verify.call_count, 1)
        self.assertEqual(practice.verifier.verify.call_args.args[1:], ((1, False), (0, False)))
        self.assertEqual(accepted[:, 0].tolist(), [4])
        self.assertEqual(labels.tolist(), [[-1, 2, -1, -1, -1, -1, -1, -1]])
        practice.controls[:, 5] = 1
        self.assertEqual(practice.finish(), (None, 2))

    def test_supplemental_targets_change_gradient_without_relabeling_experience(self):
        agent = Agent()
        data = Mock()
        x = np.stack([approach()] * 4)
        data.sample.return_value = (np.stack([approach()] * 128), np.zeros((128, 8), np.int64),
                                    np.zeros((128, 14), np.float32))
        actions = torch.zeros((4, 8), dtype=torch.int64)
        with torch.no_grad():
            policy, values, _ = agent(torch.from_numpy(x))
            old, _ = log_probs(policy, actions)
        batch = Rollout(x, actions.numpy(), old.numpy(), values.numpy(), np.zeros(4, np.float32),
                        np.full((4, 8), -1, np.int64))
        initial = [a.copy() for a in vars(batch).values()]
        targets = np.full((4, 8), -1, np.int64)
        targets[:, 1] = 2
        optimizer = torch.optim.Adam(agent.parameters(), lr=0.)
        def run(examples):
            self.assertEqual(learn(agent, optimizer, batch, data, Random(19), 8, "cpu", lambda: None,
                                   epochs=1, practice=examples), (1, 128))
            return agent.actor.bias.grad.clone()
        without = run(None)
        self.assertLess(run((x, targets))[5], without[5])
        torch.testing.assert_close(run((x[:0], targets[:0])), without)
        with self.assertRaisesRegex(ValueError, "one target"):
            run((x, targets[:1]))
        for before, after in zip(initial, vars(batch).values(), strict=True):
            np.testing.assert_array_equal(before, after)

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_captured_updates_match_eager_through_variable_examples_and_new_weights(self):
        torch.manual_seed(322)
        rng = np.random.default_rng(21)
        eager = Agent().cuda()
        fast = Agent().cuda()
        fast.load_state_dict(eager.state_dict())
        graph = CudaGradients(fast)
        optimizers = [torch.optim.Adam(model.parameters(), lr=2e-5, fused=True) for model in (eager, fast)]
        data = Mock()
        for generation, count in ((123, 0), (124, 1), (125, 24), (126, 4), (127, 25), (321, 5)):
            x = rng.normal(size=(768, INPUTS)).astype(np.float32)
            action = torch.zeros(768, 8, dtype=torch.int64, device="cuda")
            with torch.no_grad():
                policy, values, _ = eager(torch.from_numpy(x).cuda())
                logp, _ = log_probs(policy, action)
            batch = Rollout(x, action.cpu().numpy(), logp.cpu().numpy(), values.cpu().numpy() + .2,
                            rng.normal(size=768).astype(np.float32), np.ones((768, 8), np.int64))
            future = np.concatenate((rng.normal(size=(768, 9)), rng.integers(-1, 3, (768, 5))), axis=1)
            data.sample.return_value = (x, np.zeros((768, 8), np.int64), future.astype(np.float32))
            labels = np.full((count, 8), -1, np.int64)
            labels[:, 1] = 2
            labels[1::2, 6] = 1
            practice = (x[:count], labels)
            demos = Mock() if generation == 321 else None
            if demos:
                demos.sample.return_value = (x[:384], np.ones((384, 8), np.int64))
            for model, optimizer, capture in zip((eager, fast), optimizers, (None, graph), strict=True):
                torch.manual_seed(generation)
                self.assertEqual(learn(model, optimizer, batch, data, Random(), generation, "cuda",
                                       lambda: None, epochs=2, practice=practice, gradients=capture,
                                       examples=demos), (6, 768))
            self.assertIsNotNone(graph.graph)
            if count == 0:
                self.assertIsNone(graph.verified.graph)
            elif count == 1:
                verified_graph = graph.verified.graph
                self.assertIsNotNone(verified_graph)
            elif demos is None:
                # A larger-than-budget set uses eager updates without
                # discarding or resizing the verified graph.
                self.assertIs(graph.verified.graph, verified_graph)
            else:
                self.assertIsNotNone(graph.verified.graph)
                self.assertIsNot(graph.verified.graph, verified_graph)
            for regular, accelerated in zip(eager.parameters(), fast.parameters(), strict=True):
                torch.testing.assert_close(regular, accelerated, atol=1e-6, rtol=1e-5)

    @skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_search_refreshes_random_paths_and_adapts_to_time_budget(self):
        search = Search()
        rows = np.stack([approach()] * ROOTS)
        search.begin(rows, 300)
        a = search.finish()
        self.assertEqual(search.rounds, 1)
        self.assertEqual(a.shape, (ROOTS, 6))
        search.begin(rows, 5000)
        b = search.finish()
        self.assertEqual(search.rounds, 2)
        self.assertTrue(np.isfinite(b).all())
        self.assertFalse(np.array_equal(a, b))
        search.begin(rows, 0)
        search.finish()
        self.assertEqual(search.rounds, 1)
        self.assertGreater(PATHS, 1_000_000)
