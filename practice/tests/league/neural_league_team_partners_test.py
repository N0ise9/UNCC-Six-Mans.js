"""Mixed teams, independent per-car actions and deterministic partner checks."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from league_design_sim import distribution
from league_large import Policy
import league_large_cpu
from league_team_partners import Partners, _script
from match_freedom import INPUTS, PRESSES, _parameters
from neural_sparring import available
from policy import HOME


class TeamPartnersTest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.random.default_generator.manual_seed(137)
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.pool = Partners(home.name, "cpu")
        self.model = Policy()
        self.student = SimpleNamespace(model=self.model, bias=self.model.prior)
        self.x = torch.randn(12, INPUTS)*.1
        self.past = torch.randn(12, *self.model.history_shape)
        self.past[..., -1] = 1.

    def lineup(self, source, packet=None, evaluation=False):
        return self.pool.lineup(source, packet, 3, (2, 5), self.student,
                                evaluation=evaluation, seed=61)

    def test_training_only_focal_seats_supply_ppo(self):
        drive = self.lineup("aggressive")
        x, h = self.x, self.past
        a, p, v = drive(x, h, None, None, 0, False)
        focus = [2, 11]
        ally = [0, 9]
        others = [1, 3, 4, 5, 6, 7, 8, 10]
        with torch.no_grad():
            _, expected, value = distribution(self.model, self.student.bias, x, h, actual=a)
            mean, _, logits = _parameters(self.model(x, h)[0], torch.tanh)
            buttons = logits+self.student.bias >= 0.
        torch.testing.assert_close(p[focus], expected[focus])
        torch.testing.assert_close(v[focus], value[focus])
        self.assertFalse(p[others+ally].any())
        self.assertFalse(v[others+ally].any())
        torch.testing.assert_close(a[others, :5], mean[others])
        self.assertTrue(torch.equal(a[others, 5:], buttons[others]))
        torch.testing.assert_close(a[ally], _script(x[ally], "aggressive", 0, 61))

    def test_same_review_even_after_learner_changes_except_its_own_car(self):
        drive = self.lineup("passive", evaluation=True)
        rng = torch.get_rng_state()
        a, p, v = drive(self.x, self.past, None, None, 0, False)
        self.assertFalse(p.any() or v.any())
        with torch.no_grad():
            self.model.actor.bias[10:13].fill_(8.)
            self.model.condition.bias.fill_(1.)
        b = drive(self.x, self.past, None, None, 0, False)[0]
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual((a != b).any(-1).nonzero().flatten().tolist(), [2, 11])
        self.assertTrue(b[[2, 11], 5:].bool().all())
        self.assertTrue((b[[2, 11], :5] > .5).all())

    def test_frozen_generations_match_their_numpy_exports_without_rng_changes(self):
        x, h = self.x, self.past
        for version in (1, 2, 3):
            with self.subTest(version=version):
                design = Policy(memory=version == 3).export()
                if version == 1:
                    design["version"] = 1
                    for key in ("plan.weight", "plan.bias", "feedback.weight"):
                        del design["weights"][key]
                reference = league_large_cpu.Policy(design)
                packet = dict(update=100+version, design=design)
                rng = torch.get_rng_state()
                drive = self.lineup("champion", packet, evaluation=True)
                actual = drive(x, h, None, None, 0, False)[0]
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for seat in (0, 9):
                    past = h[seat, :reference.history_shape[0]].numpy()
                    raw = reference(x[seat].numpy(), past)
                    mean, _, logits = _parameters(raw, np.tanh)
                    expected = np.r_[mean.clip(-1., 1.), logits+PRESSES >= 0.]
                    np.testing.assert_allclose(actual[seat], expected, atol=1e-5)
                teacher = self.pool.teacher
                self.lineup("champion", packet)
                self.assertIs(self.pool.teacher, teacher)
                self.assertFalse(any(w.requires_grad for w in teacher.parameters()))

    def test_drivers_react_to_live_intercepts_and_distinct_styles(self):
        x = torch.zeros(2, INPUTS)
        x[:, 7] = 1.
        x[:, 10:12] = 1.
        x[:, 21] = .25
        x[:, 22] = torch.tensor([.4, -.4])
        x[:, 23] = .3
        cutting = _script(x, "aggressive", 0, 0)
        covering = _script(x, "passive", 0, 0)
        self.assertEqual(cutting[:, 1].tolist(), [-1., 1.])
        self.assertFalse(torch.equal(cutting, covering))
        torch.testing.assert_close(_script(x, "erratic", 0, 0), cutting)
        torch.testing.assert_close(_script(x, "erratic", 19, 0), covering, atol=0., rtol=0.)
        x[:, 27] = 1.
        torch.testing.assert_close(_script(x, "passive", 0, 0), cutting)

    def test_invalid_sources_and_seats_never_substitute_a_teammate(self):
        self.assertEqual(self.pool.available({}), ["aggressive", "passive", "erratic"])
        for name in ("champion", "nexto", "unknown"):
            with self.assertRaises(ValueError):
                self.lineup(name)
        for size, actors in ((1, (1,)), (2, (4,)), (3, ()), (3, (-1,))):
            with self.assertRaises(ValueError):
                self.pool.lineup("aggressive", None, size, actors, self.student,
                                 evaluation=False, seed=1)

    @unittest.skipUnless(available(HOME/"sparring"/"nexto"), "Verified local Nexto required")
    def test_nexto_holds_its_action_for_both_halves_and_uses_separate_history(self):
        self.pool = Partners(HOME, "cpu")
        drive = self.pool.lineup("nexto", None, 2, (1, 2), self.student, evaluation=True, seed=5)
        x, h = self.x[:8], self.past[:8]
        # The simulator parks extra fields after the active prefix.
        f = SimpleNamespace(cars=torch.zeros(4, 4, 19), ball=torch.zeros(4, 9), pads=torch.zeros(4, 34))
        f.cars[..., 9] = f.cars[..., 14] = 1.
        f.cars[2:] = torch.nan
        previous = torch.zeros(2, 4, 8)
        previous[0, 0, 0] = 1.
        previous[1, 3, 1] = -1.
        with patch.object(self.pool.nexto, "pick", wraps=self.pool.nexto.pick) as calls:
            first = drive(x, h, f, previous, 0, False)[0][[0, 7]]
            main = calls.call_args.args[0]
            torch.testing.assert_close(main[0][:, 0, -8:], previous[[0, 1], [0, 3]])
            self.assertTrue(all(z.isfinite().all() for z in main))
            second = drive(x, h, f, previous, 0, True)[0][[0, 7]]
            torch.testing.assert_close(first, second)
            previous.fill_(.123)
            drive(x, h, f, previous, 1, False)
            self.assertEqual(calls.call_count, 2)
            torch.testing.assert_close(calls.call_args.args[0][0][:, 0, -8:], first)
            f.cars[1, 3, 18] = 1.
            last = drive(x, h, f, previous, 2, False)[0]
            self.assertFalse(last[7].any())
            self.assertFalse(calls.call_args.args[0][0][1, 0, -8:].any())
