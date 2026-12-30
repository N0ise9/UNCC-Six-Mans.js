"""Regression checks for accelerated architecture imitation on synthetic decisions."""
from copy import deepcopy
import gc
import unittest
from unittest.mock import patch
from weakref import ref

import torch

import league_design_lessons as lessons
from match_freedom import DirectLearner, INPUTS, PRESSES


def sample(n, device):
    def noise(k):
        return torch.rand((n, k), device=device)

    targets = noise(8)
    targets[:, :5].mul_(2).sub_(1)
    targets[:, 5:].round_()
    targets[::3, 2:5] = torch.nan
    targets[::5, 6] = torch.nan
    labels = noise(lessons.play.LABELS+lessons.play.WIDTH)
    labels[::4, -10:] = torch.nan
    path = noise(lessons.imitation.FORECAST)
    path[::7, -2:] = torch.nan
    history = noise(192).view(n, 6, 32)
    history[:, :, -1] = 1.
    return lessons.Examples(noise(INPUTS), history, targets, path, labels)


class FitTests(unittest.TestCase):
    def test_no_reference_after_transfer_ends_for_all_students(self):
        student = lessons.Student("baseline", "cpu")
        teacher = DirectLearner("cpu").model.requires_grad_(False)
        teacher.bias_offset = student.bias
        data = sample(61, "cpu")
        with patch.object(lessons, "reference", wraps=lessons.reference) as ref:
            lessons.teach({"a":student}, data, "ssl", teacher, {"a":lessons.TRANSFER_END})
            ref.assert_not_called()
            other = lessons.Student("attention", "cpu")
            lessons.teach({"a":student, "b":other}, data, "ssl", teacher,
                          {"a":lessons.TRANSFER_END, "b":1})
            ref.assert_called_once()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class CudaFitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(711)
        self.teacher = DirectLearner("cuda").model.requires_grad_(False)
        self.teacher.bias_offset = torch.as_tensor(PRESSES, device="cuda")

    def compare(self, a, b):
        def flat(values):
            return torch.cat([v.detach().reshape(-1) for v in values])
        torch.testing.assert_close(flat(a.params), flat(b.params), rtol=1e-5, atol=1e-6)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            x, y = [flat(s.optimizer.state[p][key] for p in s.params) for s in (a, b)]
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
        self.assertEqual(a.optimizer.param_groups[0]["lr"], b.optimizer.param_groups[0]["lr"])

    def test_eager_parity_on_full_and_short_batches_after_ppo_and_reload(self):
        data = sample(2*lessons.BATCH+77, "cuda")
        for name in lessons.design.NAMES:
            with self.subTest(name=name):
                slow = lessons.Student(name, "cuda")
                fast = lessons.Student(name, "cuda", deepcopy(slow.state()))
                slow.capture = False
                for n, rank in [(4_000, "pro"), (13_000_000, "ssl"), (80_000_000, "elite")]:
                    before = torch.cuda.get_rng_state()
                    losses = []
                    for student in (slow, fast):
                        torch.cuda.set_rng_state(before)
                        losses.append(lessons.teach({name:student}, data, rank, self.teacher,
                                                    {name:n})[name])
                        if student is slow:
                            expected = torch.cuda.get_rng_state()
                    self.assertTrue(torch.equal(expected, torch.cuda.get_rng_state()))
                    self.assertAlmostEqual(*losses, places=5)
                    self.assertIsNotNone(fast.fast)
                    self.assertTrue(fast.history_graph)
                    self.assertEqual(fast.fast.guided, n < lessons.TRANSFER_END)
                    self.compare(slow, fast)
                    for s in (slow, fast):
                        s.reinforce(s.model.actor.weight.square().mean())
                    if n == 13_000_000:
                        fast = lessons.Student(name, "cuda", deepcopy(fast.state()))

    def test_history_updates_share_one_buffer_and_preserve_draws(self):
        students = {k:lessons.Student(k, "cuda") for k in ("gru", "residual")}
        x = sample(lessons.BATCH, "cuda").x
        for _ in range(3):
            previous = torch.cuda.get_rng_state()
            expected = x.clone()
            lessons.imitation.perturb_history(expected, probability=.35)
            after = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(previous)
            result = lessons.perturb(students, x)
            self.assertTrue(torch.equal(after, torch.cuda.get_rng_state()))
            self.assertTrue(torch.equal(expected, result))
            self.assertIs(students["gru"].history_graph, students["residual"].history_graph)
            self.assertTrue(students["gru"].history_graph)
        graph = ref(students["gru"].history_graph)
        del students
        gc.collect()
        self.assertIsNone(graph())

    def test_reloaded_optimizer_replaces_captured_state_and_releases_old_graph(self):
        student = lessons.Student("joint", "cuda")
        data = sample(lessons.BATCH, "cuda")
        student.fit(data, None, lessons.TRANSFER_END, "pro")
        first = ref(student.fast)
        eager = lessons.Student("joint", "cuda", deepcopy(student.state()))
        eager.capture = False
        student.optimizer.load_state_dict(deepcopy(student.optimizer.state_dict()))
        for model in (student, eager):
            model.fit(data, None, lessons.TRANSFER_END+4000, "elite")
        self.compare(student, eager)
        gc.collect()
        self.assertIsNone(first())

    def test_nonfinite_step_blocks_following_updates_and_protects_moments(self):
        student = lessons.Student("residual", "cuda")
        data = sample(lessons.BATCH, "cuda")
        student.fit(data, None, lessons.TRANSFER_END, "pro")
        self.assertIsNotNone(student.fast)
        expected = deepcopy(student.state())
        bad = data._replace(x=torch.full_like(data.x, torch.nan))
        student.fit(bad, None, lessons.TRANSFER_END, "pro", defer=True)
        student.fit(data, None, lessons.TRANSFER_END, "ssl", defer=True)
        with self.assertRaises(FloatingPointError):
            student.fit(lessons.Examples(*(v[:9] for v in data)), None, lessons.TRANSFER_END, "ssl")
        for key in ("model", "aux"):
            torch.testing.assert_close(student.state()[key], expected[key], rtol=0., atol=0.)
        torch.testing.assert_close(student.optimizer.state_dict()["state"], expected["optimizer"]["state"],
                                   rtol=0., atol=0.)

    def test_low_memory_uses_regular_optimizer(self):
        student = lessons.Student("joint", "cuda")
        data = sample(lessons.BATCH, "cuda")
        with patch("torch.cuda.mem_get_info", return_value=(0, 0)):
            student.fit(data, None, lessons.TRANSFER_END, "pro")
        self.assertIsNone(student.fast)
        self.assertEqual(student.optimizer.state[student.model.actor.weight]["step"].item(), 1.)
