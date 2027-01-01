"""End-to-end checks for the large driver's training, exam and LAN handoff."""
from base64 import b64decode
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import torch

import league_design_check as check
import league_live
import league_memory
import match_brain
from tests.league import neural_league_design_live_test as fixtures
from competitive_checks import driver
from league_brain import DesignTrace, Trace
from league_brain_activity import ATTENTION, WIDTH, encode
from league_design_cpu import motion
from league_large import Policy
from league_precision import midpoint
from match_free_play import Adapter
from match_freedom import INPUTS, PRESSES, output_for
from match_live import Driver, Session, available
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

    def test_learner_is_opt_in_and_shared_by_all_seats_until_rematch(self):
        self.publish()
        prior = self.packet.read_bytes()
        def save(update):
            snapshot = dict(self.winner, update=update, directSpawns=0)
            league_live.publish_learner(self.folder, snapshot, 55, self.academy)

        save(920)
        self.assertEqual(self.packet.read_bytes(), prior)
        self.assertEqual(Session(self.home).updates, 850)
        (self.home/"match/lan-teams.json").write_text('{"controlMode":"league"}')
        self.assertEqual(available(self.home), 975)
        session = Session(self.home)
        first = Driver(session)
        save(921)
        session.observe(0.)
        self.assertEqual((session.control_mode, session.updates, session.generation), ("league", 921, 976))
        session.brain = Mock()
        session.experience = Mock()
        sim = Simulation(44, 1)
        sim.reset("midfield")
        frame = sim.neural_frame(0)
        first.step(frame, lan=True, bots_only=True)
        session.brain.offer.assert_called_once()
        session.experience.offer.assert_not_called()
        self.assertEqual(first.actor.moves.direct_spawns, 0)
        self.assertEqual(first.actor.design.name, "large")
        self.assertEqual(check.parity(self.model, first.actor.design)["decisions"], 64)
        save(930)
        self.assertEqual(available(self.home), 985)
        session.observe(20.)
        second = Driver(session)
        self.assertIs(first.actor, second.actor)
        self.assertEqual(session.updates, 921)
        session.observe(21., ended=True)
        session.observe(22.)
        self.assertEqual(session.updates, 930)
        self.assertTrue(first.changed and second.changed)
        self.assertEqual(self.packet.read_bytes(), prior)

    def test_league_learner_and_approved_export_cannot_substitute_each_other(self):
        self.publish()
        selected = self.home/"match/lan-teams.json"
        selected.write_text('{"controlMode":"league"}')
        self.assertIsNone(available(self.home))
        with self.assertRaises(ValueError):
            league_live.publish_learner(self.folder, fixtures.packet(), 55, self.academy)
        league_live.publish_learner(self.folder, self.winner, 55, self.academy)
        session = Session(self.home)
        session.observe(0.)
        learner = self.folder/league_live.LEARNER_FILE
        data = learner.read_bytes()
        self.flag.unlink()
        self.assertIsNone(available(self.home))
        self.flag.touch()
        learner.write_bytes(self.packet.read_bytes())
        self.packet.write_bytes(data)
        self.assertIsNone(available(self.home))
        self.assertIsNone(league_live.available(self.home))
        session.observe(1., ended=True)
        session.observe(2.)
        self.assertTrue(session.unavailable)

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
        expected = np.zeros(league_memory.SHAPE, np.float32)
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
            expected[:32] = np.vstack((expected[1:32], motion(x)))
            expected[32:] = league_memory.update_memory(expected[32:], league_memory.features(x))
        self.assertFalse(other.weights.motion_history.any())
        np.testing.assert_array_equal(output_for(actor, x), actor.design(x, windows[0]))
        probe = np.stack(samples), np.stack(windows)
        self.assertEqual(check.parity(self.model, actor.design, probe)["decisions"], len(samples))
        self.assertEqual(check.parity(self.model, actor.design)["decisions"], 64)
        with self.assertRaises(ValueError):
            check.parity(self.model, actor.design, (probe[0], probe[1][:, -6:]))
        adapter.step(replace(f, scores=(1, 0)), None, None)
        self.assertFalse(adapter.weights.motion_history[:-1].any())
        np.testing.assert_array_equal(adapter.weights.motion_history[-1], expected[-1])
        adapter.step(replace(f, time=0.), None, None)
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
        self.assertEqual(window.shape, league_memory.SHAPE)
        self.assertGreater(window[:, -1].sum(), 6)
        seat.step(replace(frame, time=10/15), bots_only=True)
        np.testing.assert_array_equal(actor.motion_history, window)
        self.assertEqual(ctrl, fixtures.command(actor.design, obs, window))
        row = match_brain.decision(actor, obs, f, ctrl, 9, move=move)
        self.assertEqual(len(b64decode(row["network"])), WIDTH)
        for name, values in zip(("h1", "h2"), actor.design.trace(obs, window)[:2], strict=True):
            self.assertEqual(row[name], match_brain._activity(values[:96]))
        preview = match_brain.snapshot("lan", actor, generation, "LAN", 0, 1, [row])
        self.assertEqual((preview["hiddenWidth"], preview["architecture"]), (512, "large"))
        match = seat.direct.match_summary()
        self.assertGreater(match[-1], 0.)
        seat.reset(same_game=True)
        np.testing.assert_array_equal(seat.direct.match_summary(), match)
        self.assertFalse(seat.direct.weights.motion_history[:-1].any())
        seat.reset()
        self.assertFalse(seat.direct.match_summary().any())

    @torch.no_grad()
    def test_training_brain_samples_conditioned_axes_up_to_terminal_tick(self):
        student = SimpleNamespace(model=self.model, bias=torch.as_tensor(PRESSES))
        view = DesignTrace(Trace(self.home, 55, 850), "large", 0, 1, 1)
        state = SimpleNamespace(ball=torch.zeros(1, 9), cars=torch.zeros(1, 2, 19),
                                scores=torch.zeros(1, 2), events=torch.zeros(1, 2, 7))
        state.cars[0, 0, 9:15] = torch.tensor([0., 1., 0., 0., 0., -1.])
        state.cars[0, 1, 9:15] = torch.tensor([0., 0., 1., -1., 0., 0.])
        score = SimpleNamespace(credits=torch.zeros(1, 2, 8))
        rows = []
        for i in range(3):
            if i == 1:
                state.cars[0, 1, 18] = 1.
                state.cars[0, 0, 9:15] = 0.
            row = SimpleNamespace(x=torch.zeros(2, INPUTS), past=torch.zeros(2, *league_memory.SHAPE),
                                  a=torch.zeros(2, 8), earned=torch.zeros(2), value=torch.zeros(2),
                                  terminal=torch.tensor([False, i == 1]))
            row.a[1, 5:] = 1.
            view.before(state, torch.zeros(1, 3))
            view.after(state, score, row.a[None])
            rows.append(row)
        clip = view.packet(student, rows)
        # The same terminal flag can mean a demolition in a live game.
        # Regulation supplies the real match boundary and keeps the respawn.
        view.match = dict(id=12345, start=96, done=False, score=[0, 0])
        view.overtime = [torch.tensor(False)]*3
        watched = view.packet(student, rows)
        self.assertEqual(len(watched["frames"]), 3)
        self.assertEqual(watched["match"], view.match)
        self.assertNotIn("match", clip)
        self.assertEqual((clip["architecture"], clip["hiddenWidth"]), ("large", 512))
        self.assertEqual(len(clip["frames"]), 2)
        first = clip["frames"][0]
        self.assertEqual(first["attitude"], [[0., 0., 1., -1., 0., 0.], [0., 1., 0., 0., 0., -1.]])
        self.assertEqual(clip["frames"][1]["attitude"], [None, None])
        self.assertEqual(len(first["hitboxes"]), 2)
        self.assertEqual(first["hitboxes"][0], (120.50738, 86.69941, 38.659073, 13.87566, 0., 20.754988))
        self.assertEqual((len(first["h1"]), len(first["h2"])), (96, 96))
        self.assertEqual(len(b64decode(first["network"])), WIDTH)
        hidden = self.model(row.x, row.past)[1]
        axes = 1.1*self.model.actions(hidden, row.a[:, 5:]).tanh()
        np.testing.assert_allclose(first["policy"][:5], axes[1].clamp(-1., 1.).numpy(), atol=1e-6)

    @torch.no_grad()
    def test_layer_capture_matches_cpu_and_preserves_control_and_rng(self):
        cpu = driver(self.winner).design
        x = torch.randn(5, INPUTS)*.3
        h = torch.randn(5, *league_memory.SHAPE)
        h[..., -1] = 1.
        h[0] = 0.
        state = torch.get_rng_state()
        expected = self.model(x, h)[0]
        capture = {}
        actual = self.model(x, h, activity=capture)[0]
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for i, text in enumerate(encode(capture, len(x))):
            trace = {}
            cpu.trace(x[i].numpy(), h[i].numpy(), activity=trace)
            self.assertEqual(set(capture), set(trace))
            for k in capture.keys()-{"pools"}:
                np.testing.assert_allclose(capture[k][i].numpy(), trace[k], atol=3e-6)
            a, b = [np.frombuffer(b64decode(v), dtype=np.uint8) for v in (text, encode(trace)[0])]
            self.assertEqual(len(a), 18262)
            if not i:
                self.assertFalse(a[ATTENTION-128:ATTENTION].any())
            np.testing.assert_allclose(a[:ATTENTION], b[:ATTENTION], atol=1)
            np.testing.assert_allclose(a[ATTENTION:].view(np.int8), b[ATTENTION:].view(np.int8), atol=1)
