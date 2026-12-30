"""End-to-end checks for the large driver's training, exam and LAN handoff."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

import league_design_check as check
import league_live
import match_brain
import neural_league_design_live_test as fixtures
from competitive_checks import driver
from league_brain import DesignTrace, Trace
from league_design_cpu import motion
from league_large import Policy
from league_precision import midpoint
from match_free_play import Adapter
from match_freedom import INPUTS, PRESSES, output_for
from match_live import Driver, Session
from simulation import Simulation


class LargeLive(TestCase):
    def setUp(self):
        fixtures.DesignLive.setUp(self)
        (self.folder/"champions").mkdir()
        self.enabled.touch()
        self.flag = self.folder/"large.enabled"
        self.flag.touch()
        self.archive = self.folder/"champions/large-850.pt"
        self.packet = self.folder/league_live.LARGE_FILE
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(6492)
            self.model = Policy().eval()
        self.winner = check.packet(self.model, 850, fixtures.template())
        self.winner.update(directSpawns=31, handoff=dict(audit=1))

    def publish(self):
        torch.save(self.winner, self.archive)
        league_live.publish_design(self.folder, self.winner, 55, self.academy)

    def test_publication_is_bound_to_approval_and_switches_only_between_matches(self):
        league_live.publish_design(self.folder, fixtures.packet(), 55, self.academy)
        prior = {path: path.read_bytes() for path in (self.folder/league_live.FILE, self.design)}
        session = Session(self.home)
        session.observe(0.)
        self.assertEqual(session.actor.design.name, "motion")
        self.publish()
        session.observe(1.)
        self.assertEqual(session.actor.design.name, "motion")
        session.observe(2., ended=True)
        session.observe(3.)
        self.assertEqual(session.generation, 905)
        self.assertEqual(session.actor.design.name, "large")
        self.assertEqual(session.actor.moves.direct_spawns, 31)
        for name, param in self.winner["design"]["weights"].items():
            np.testing.assert_array_equal(session.actor.design.w[name], param.numpy())
        for path, data in prior.items():
            self.assertEqual(path.read_bytes(), data)
        self.flag.unlink()
        self.assertEqual(league_live.load(self.home, 55)[2].design.name, "motion")
        self.flag.touch()

        # Neither a changed actor nor a changed kickoff assignment may inherit
        # the approval belonging to a different set of match decisions.
        original = self.packet.read_bytes()
        with self.assertRaises(ValueError):
            league_live.publish(self.folder, self.winner, 55, self.academy)
        with self.assertRaises(ValueError):
            league_live.publish_design(self.folder, dict(self.winner, directSpawns=0), 55, self.academy)
        self.winner["design"]["weights"]["actor.bias"][0] += .02
        with self.assertRaises(ValueError):
            league_live.publish_design(self.folder, self.winner, 55, self.academy)
        self.assertEqual(self.packet.read_bytes(), original)
        self.packet.write_bytes(self.design.read_bytes())
        self.assertIsNone(league_live.available(self.home))
        self.packet.write_bytes(original)
        torch.save(self.winner, self.archive)
        self.assertIsNone(league_live.available(self.home))

    def test_exam_parity_with_complete_live_history_and_independent_seats(self):
        actor = driver(self.winner)
        sim = Simulation(37, 1)
        sim.reset("midfield")
        first = sim.neural_frame(0)
        adapter, other = Adapter(actor, None), Adapter(actor, None)
        samples, windows = [], []
        expected = np.zeros((32, 32), np.float32)
        for tick in range(36):
            f = replace(first, time=tick/15, me=replace(first.me, boost=20+tick))
            x = adapter.prepare(f, None, None)
            samples.append(x)
            windows.append(adapter.weights.motion_history.copy())
            np.testing.assert_array_equal(windows[-1], expected)
            action, _ = adapter.step(f, None, None, prepared=x)
            self.assertEqual(action, fixtures.command(actor.design, x, expected))
            mid = midpoint(x, f, action)
            self.assertEqual(adapter.midpoint(f), fixtures.command(actor.design, mid, expected))
            expected = np.vstack((expected[1:], motion(x)))
        self.assertFalse(other.weights.motion_history.any())
        np.testing.assert_array_equal(output_for(actor, x), actor.design(x, windows[0]))
        probe = np.stack(samples), np.stack(windows)
        self.assertEqual(check.parity(self.model, actor.design, probe)["decisions"], len(samples))
        self.assertEqual(check.parity(self.model, actor.design)["decisions"], 64)
        with self.assertRaises(ValueError):
            check.parity(self.model, actor.design, (probe[0], probe[1][:, -6:]))
        adapter.step(replace(f, scores=(1, 0)), None, None)
        self.assertFalse(adapter.weights.motion_history.any())

    def test_lan_brain_samples_the_executed_large_network(self):
        self.publish()
        session = Session(self.home)
        session.brain = Mock()
        seat = Driver(session)
        sim = Simulation(44, 1)
        sim.reset("midfield")
        frame = sim.neural_frame(0)
        for i in range(10):
            seat.step(replace(frame, time=i/15), bots_only=True)
        _, actor, generation, f, obs, ctrl, move = session.brain.offer.call_args.args
        window = actor.motion_history.copy()
        self.assertEqual(window.shape, (32, 32))
        self.assertGreater(window[:, -1].sum(), 6)
        seat.step(replace(frame, time=10/15), bots_only=True)
        np.testing.assert_array_equal(actor.motion_history, window)
        self.assertEqual(ctrl, fixtures.command(actor.design, obs, window))
        row = match_brain.decision(actor, obs, f, ctrl, 9, move=move)
        for name, values in zip(("h1", "h2"), actor.design.trace(obs, window)[:2], strict=True):
            self.assertEqual(row[name], match_brain._activity(values[:96]))
        preview = match_brain.snapshot("lan", actor, generation, "LAN", 0, 1, [row])
        self.assertEqual((preview["hiddenWidth"], preview["architecture"]), (512, "large"))

    @torch.no_grad()
    def test_training_brain_samples_conditioned_axes_up_to_terminal_tick(self):
        student = SimpleNamespace(model=self.model, bias=torch.as_tensor(PRESSES))
        view = DesignTrace(Trace(self.home, 55, 850), "large", 0, 1, 1)
        state = SimpleNamespace(ball=torch.zeros(1, 9), cars=torch.zeros(1, 2, 19),
                                scores=torch.zeros(1, 2), events=torch.zeros(1, 2, 7))
        score = SimpleNamespace(credits=torch.zeros(1, 2, 8))
        rows = []
        for i in range(3):
            row = SimpleNamespace(x=torch.zeros(2, INPUTS), past=torch.zeros(2, 32, 32),
                                  a=torch.zeros(2, 8), earned=torch.zeros(2), value=torch.zeros(2),
                                  terminal=torch.tensor([False, i == 1]))
            row.a[1, 5:] = 1.
            view.before(state, torch.zeros(1, 3))
            view.after(state, score, row.a[None])
            rows.append(row)
        clip = view.packet(student, rows)
        self.assertEqual((clip["architecture"], clip["hiddenWidth"]), ("large", 512))
        self.assertEqual(len(clip["frames"]), 2)
        first = clip["frames"][0]
        self.assertEqual((len(first["h1"]), len(first["h2"])), (96, 96))
        hidden = self.model(row.x, row.past)[1]
        axes = 1.1*self.model.actions(hidden, row.a[:, 5:]).tanh()
        np.testing.assert_allclose(first["policy"][:5], axes[1].clamp(-1., 1.).numpy(), atol=1e-6)
