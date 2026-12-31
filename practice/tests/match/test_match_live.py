"""Local RLBot packet and policy boundaries without starting Rocket League."""
from collections import Counter
from dataclasses import replace
import json
import os
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from rlbot import config, flat

from arena import Car, Controls, Frame
from bot import AGENT_ID, MatchBot, Phase, main, observation
from match_freedom import Direct
from match_live import Driver, FILE, SHAPES, Session, available, load, publish
from tests.runtime.test_bot import packet


class MatchPlayer(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for folder in ("match", "academy"):
            (self.home/folder).mkdir()
            (self.home/folder/"enabled").touch()
        (self.home/"academy/status.json").write_text("{}")
        self.report = dict(generation=8123, academy=dict(run=135, generation=225, count=84))
        self.w = tuple(np.zeros(d, np.float32) for d in SHAPES)
        skills = patch("match_skills.Skills")
        self.motor = skills.start().return_value
        self.addCleanup(skills.stop)
        self.motor.rows = {"run": [135], "generation": [225]}
        self.publish()
        self.session = Session(self.home)

    def publish(self):
        publish(self.home/"match", self.report, self.w)

    def create(self):
        client = MatchBot(AGENT_ID, self.session)
        client.match_config = config.load_match_config(Path(__file__).resolve().parents[2] / "rlbot.toml")
        client.index, client.team, client.player_id = 1, 0, 99
        client.initialize()
        return client

    def test_game_end_while_already_idle_also_discards_match_context(self):
        client = self.create()
        client.previous = object()
        with patch.object(client.driver, "reset") as reset:
            client.get_output(packet(1., Phase.Paused))
            client.get_output(packet(2., Phase.Paused))
            reset.assert_called_once_with(True)
            reset.reset_mock()
            client.get_output(packet(3., Phase.Ended, ball=False))
            client.get_output(packet(4., Phase.Ended, ball=False))
            reset.assert_called_once_with(False)

    def test_zero_clock_ball_in_play_never_produces_a_negative_lan_trace(self):
        client = self.create()
        for remaining, overtime, unlimited, expected in (
                (-1.01, False, False, 0.), (20., False, False, 20.),
                (19., True, False, 0.), (-4., False, True, None)):
            model = packet(1.)
            clock = flat.MatchInfo(game_time_remaining=remaining, is_overtime=overtime, is_unlimited_time=unlimited)
            p = flat.GamePacket(match_info=clock, players=model.players, teams=model.teams, balls=model.balls)
            self.assertEqual(observation(client, p, (0, 0), False).remaining, expected)

    def test_atomic_latest_generation_and_mismatched_academy(self):
        self.assertEqual(available(self.home), 8123)
        self.assertFalse(load(self.home)[1][0].flags.writeable)
        self.w[2][0, 0] = math.inf
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(available(self.home), 8123)
        self.w[2][0, 0] = 0.
        self.report["academy"]["run"] += 1
        self.publish()
        self.assertIsNone(available(self.home))
        (self.home/"match"/FILE).write_bytes(b"incomplete")
        self.assertIsNone(available(self.home))

    def test_independent_inputs_pin_until_rematch_and_protected_mode_restores_reference(self):
        from lan_lineup import dashboard
        from match_controls import FILE as DIRECT, publish_controls
        from match_freedom import SHAPES as ACTOR

        self.report["freedom"] = dict(foundationGeneration=8000, updates=123)
        actor = tuple(np.zeros(d, np.float32) for d in ACTOR)
        actor[-1][0] = -4.
        actor[-1][10:13] = 20.
        publish_controls(self.home/"match", self.report, self.w, actor)
        view = dashboard(home=self.home, pack=self.home/"absent")
        self.assertEqual(view["controlMode"], "learner")
        self.session = Session(self.home)
        self.assertEqual(self.session.control_mode, "learner")
        self.assertFalse(self.session.actor[0].flags.writeable)
        client = self.create()
        self.motor.refine.return_value = Controls(1.)
        with patch.object(client.driver.seat, "drive", return_value=Controls(1.)):
            for tick in range(8):
                c = client.get_output(packet(1.+tick/120))
                self.assertEqual(c.throttle, -1.)
                self.assertTrue(c.jump and c.boost and c.handbrake)
            state = json.loads((self.home/"match/playing.json").read_bytes())
            self.assertEqual(state["controlUpdates"], 123)
            self.assertEqual(state["foundationGeneration"], 8000)
            self.assertEqual(state["controlMode"], "learner")
            dashboard(("norm", "norm"), home=self.home, control_mode="protected", pack=self.home/"absent")
            self.assertEqual(client.get_output(packet(1.2)).throttle, -1.)
            client.get_output(packet(1.3, Phase.Ended, ball=False))
            self.assertEqual(client.get_output(packet(2.)).throttle, 1.)
            self.assertEqual(self.session.control_mode, "protected")
            self.assertEqual(self.session.generation, 8000)
            self.assertIsNone(client.driver.direct)
        with self.assertRaises(ValueError):
            actor[-1][0] = math.inf
            publish_controls(self.home/"match", self.report, self.w, actor)
        self.assertEqual(Session(self.home).control_mode, "protected")
        (self.home/"match"/DIRECT).write_bytes(b"broken")
        self.assertEqual(Session(self.home).control_mode, "standard")

    def test_pin_latest_until_rematch_and_never_drive_other_slots(self):
        client = self.create()
        car = client.driver.seat
        with patch.object(car, "drive", return_value=Controls(1., .25)) as drive:
            self.assertEqual(client.get_output(packet(1.)).throttle, 1.)
            self.assertEqual(json.loads((self.home/"match/playing.json").read_bytes())["generation"], 8123)
            self.report["generation"] += 1
            self.publish()
            client.get_output(packet(2., Phase.Countdown))
            client.get_output(packet(3., Phase.Kickoff))
            self.assertEqual(self.session.generation, 8123)
            self.assertIs(self.session.weights, car.weights)
            for p in (packet(3.1, is_bot=False), packet(3.1, player_id=31), packet(3.1, team=1),
                      packet(3.1, Phase.Paused), packet(4., Phase.Ended, ball=False)):
                self.assertEqual(client.get_output(p).pack(), flat.ControllerState().pack())
            self.assertEqual(drive.call_count, 2)
            client.get_output(packet(5.))
            self.assertEqual(self.session.generation, 8124)
            self.assertIs(self.session.weights, car.weights)

    def test_15hz_selection_120hz_correction_receives_intermediate_contact_once(self):
        client = self.create()
        self.motor.refine.return_value = Controls(1.)
        with patch.object(client.driver.seat, "drive", return_value=Controls(1.)) as drive:
            for i in range(17):
                stamp = flat.Touch(1+2/120) if i >= 2 else None
                p = packet(1+i/120, latest_touch=stamp)
                client.get_output(p)
                client.get_output(p)
            self.assertEqual([call.args[0].touched for call in drive.call_args_list], [False, True, False])
            self.assertEqual(self.motor.refine.call_count, 14)

    def test_first_man_is_shared_even_when_clients_receive_different_ticks(self):
        me = Car(0, 0, (0, -425, 17), (0, 930, 0), math.pi/2, 40.)
        mate = Car(1, 0, (485, 0, 17), (-1280, 0, 0), math.pi, 40.)
        f = Frame(1., me, (mate,), (0, 0, 93), (0, 0, 0))
        later = replace(f, time=1.05, me=replace(mate, pos=(385, 0, 17)), others=(me,))
        plan, counts = self.session.plans[0], Counter()
        a = plan.assign(f, 15, (2, 3), counts)
        b = plan.assign(later, 15, (2, 3), counts)
        self.assertEqual({a.rank, b.rank}, {0, 1})
        self.assertEqual(a.leader, b.leader)
        self.assertEqual(counts["rotationSamples"], 1)
        plan.assign(later, 15, (2, 4), counts)
        plan.assign(later, 16, (2, 4), counts)
        self.assertEqual(counts["rotationSamples"], 3)
        surviving = replace(later, others=(replace(me, demolished=True),))
        self.assertEqual(plan.assign(surviving, 16, (2, 4), counts).leader, mate.id)
        self.assertEqual(counts["rotationSamples"], 4)
        self.assertIsNone(plan.assign(replace(f, kickoff=True), 16, (2, 4), counts))

    def test_status_writes_do_not_block_control_or_create_a_backlog(self):
        writer = self.session.writer = Mock()
        writer.submit.return_value.done.return_value = False
        with patch("match_live.monotonic", side_effect=(1., 5., 9.)):
            self.session.observe(1.)
            self.session.observe(5.)
            self.assertEqual(writer.submit.call_count, 1)
            writer.submit.return_value.done.return_value = True
            self.session.observe(9.)
        self.assertEqual(writer.submit.call_count, 2)
        self.assertEqual(writer.submit.call_args.args[1]["generation"], 8123)

    def test_playtime_sums_driven_seats_once_per_tick_and_survives_restart(self):
        path = self.home/"match/lan-playtime.json"
        clients = self.create(), self.create()
        clients[1].index, clients[1].team, clients[1].player_id = 0, 1, 40
        players = [flat.PlayerInfo(team=c.team, player_id=c.player_id, is_bot=True) for c in clients[::-1]]
        with patch("match_live.Driver.step", return_value=Controls()):
            for tick in range(121):
                p = packet(1.+tick/120, Phase.Kickoff if tick < 15 else Phase.Active)
                p = flat.GamePacket(match_info=p.match_info, players=players, teams=p.teams, balls=p.balls)
                for c in clients:
                    c.get_output(p)
                    c.get_output(p)
            for c in clients:
                c.get_output(packet(3., Phase.Ended))
            self.assertEqual(json.loads(path.read_bytes()), {"version": 1, "activeMs": 2000})
            self.session = Session(self.home)
            client = self.create()
            client.get_output(packet(.1))
            client.get_output(packet(.225))
            self.session.flush_playtime()
            self.session.flush_playtime()
            self.assertEqual(json.loads(path.read_bytes())["activeMs"], 2125)

    def test_playtime_only_credits_continuous_active_packets(self):
        client = self.create()
        with patch.object(client.driver, "step", return_value=Controls()):
            for p in (packet(1.), packet(1.125), packet(1.0625), packet(1.125), packet(1.25),
                      packet(1.3, Phase.Paused), packet(1.4), packet(1.5, Phase.Replay),
                      packet(1.6), packet(1.7, demolished_timeout=.1), packet(1.8),
                      packet(1.9, player_id=10), packet(2.), packet(2.1, scores=(1, 0)),
                      packet(2.2), packet(2.3, Phase.Kickoff), packet(4.)):
                client.get_output(p)
            client.match_config.freeplay = True
            client.get_output(packet(4.1))
            client.get_output(packet(4.2))
            client.match_config.freeplay = False
            client.get_output(packet(4.3))
            self.session.unavailable = True
            client.get_output(packet(4.4))
            client.get_output(packet(4.5))
        self.assertAlmostEqual(self.session.played, .25)

    def test_playtime_writer_preserves_bad_files_and_retries_a_failed_save(self):
        path = self.home/"match/lan-playtime.json"
        self.session.played = .125
        writer = self.session.writer = Mock()
        self.session.observe(1., ended=True)
        self.session.observe(1., ended=True)
        writer.submit.assert_called_once()
        save = writer.submit.call_args.args[0]
        for bad in (b"broken", b'{"version":1,"activeMs":true}', b'{"version":2,"activeMs":100}'):
            path.write_bytes(bad)
            save()
            self.assertEqual(path.read_bytes(), bad)
        path.write_text('{"version":1,"activeMs":30}')
        with patch("match_live.save_snapshot", side_effect=OSError):
            save()
        self.session.played += .25
        save()
        self.assertEqual(json.loads(path.read_bytes())["activeMs"], 405)

    def test_periodic_playtime_and_shutdown_use_the_status_writer(self):
        from concurrent.futures import ThreadPoolExecutor
        path = self.home/"match/lan-playtime.json"
        with ThreadPoolExecutor(max_workers=1) as writer:
            self.session.writer = writer
            self.session.played = .35
            self.session.observe(1.)
            self.session.receipt.result(5)
            self.assertEqual(json.loads(path.read_bytes())["activeMs"], 350)
            self.session.played += .25
            self.session.flush_playtime()
        self.assertEqual(json.loads(path.read_bytes())["activeMs"], 600)

    def test_all_phase_two_cars_share_session_and_local_forecasts(self):
        env = dict(NORM_CARS="6", RLBOT_SERVER_IP="127.0.0.1", RLBOT_SERVER_PORT="23234",
                   RLBOT_AGENT_ID=AGENT_ID)
        with patch.dict(os.environ, env), patch("bot.driving_lock"), patch("match_live.enabled", return_value=True), \
                patch("match_live.Session", return_value=self.session), patch.object(MatchBot, "run", autospec=True) as run:
            main()
        self.assertEqual(run.call_count, 6)
        self.assertEqual(sorted(call.args[0].seat_phase for call in run.call_args_list), list(range(6)))
        for call in run.call_args_list:
            self.assertIs(call.args[0].session, self.session)
            self.assertFalse(call.kwargs["wants_ball_predictions"])

    def large_seat(self, phase):
        if not isinstance(self.session.actor, Direct):
            design = SimpleNamespace(name="large", history_shape=(36, 32),
                                     trace=lambda x, h: (None, None, np.zeros(14, np.float32)))
            self.session.actor = Direct((), precision=True, design=design)
            self.session.control_mode = "champion"
            self.session.brain = Mock()
        return Driver(self.session, seat_phase=phase)

    def test_large_seats_spread_open_play_inference_and_keep_the_shared_game_clock(self):
        from match_brain_lan import _window
        cars = tuple(Car(i, i//3, (i*300, 1700*(2*(i//3)-1), 17), (0, 0, 0), 0., 35.) for i in range(6))
        roster = tuple((c.id, c.team) for c in cars)
        seats = [self.large_seat(i) for i in range(6)]
        for seat in seats:
            seat.direct.midpoint = Mock(wraps=seat.direct.midpoint)
        for plan in self.session.plans:
            plan.assign = Mock(wraps=plan.assign)
        for tick in range(96):
            for i, seat in enumerate(seats):
                f = Frame(tick/120., cars[i], cars[:i]+cars[i+1:], (0, 0, 93), (0, 0, 0), kickoff=tick < 16)
                action = seat.step(f, roster, lan=True)
                self.assertEqual(seat.step(f, roster, lan=True), action)
        seen = [[] for _ in seats]
        for call in self.session.brain.offer.call_args_list:
            f = call.args[3]
            seen[f.me.id].append(round(f.time*120))
            self.assertEqual(_window(f), len(seen[f.me.id])-1)
        for i, seat in enumerate(seats):
            expected = [8*w+min(i, max(0, w-2)) for w in range(12)]
            self.assertEqual(seen[i], expected)
            self.assertEqual([round(c.args[0].time*120) for c in seat.direct.midpoint.call_args_list],
                             [t+4 for t in expected if t+4 < 96])
        for plan in self.session.plans:
            self.assertEqual([c.args[1] for c in plan.assign.call_args_list],
                             [w for w in range(12) for _ in range(3)])

    def test_large_seat_resets_on_substitution_and_never_waits_for_a_missing_packet(self):
        seat = self.large_seat(5)
        me = Car(0, 0, (0, -425, 17), (0, 930, 0), math.pi/2, 40.)
        other = replace(me, id=1, team=1)
        f = Frame(0., me, (other,), (0, 0, 93), (0, 0, 0))
        for tick in range(48):
            seat.step(replace(f, time=tick/120.), lan=True)
        self.assertEqual(seat.phase, 5)
        before = seat.trace_play
        f = replace(f, me=replace(me, id=2))
        seat.step(replace(f, time=48/120.), lan=True)
        self.assertIsNot(seat.trace_play, before)
        self.assertEqual(seat.phase, 0)
        # Low-rate packets may miss the assigned phase entirely.
        for tick in (56, 64, 72):
            seat.step(replace(f, time=tick/120.), lan=True)
            self.assertEqual(seat.window, tick//8)
        for tick in range(73, 120):
            seat.step(replace(f, time=tick/120.), lan=True)
        self.assertEqual(seat.phase, 5)
        seat.reset()
        self.assertIsNone(seat.last_tick)
        self.assertIsNone(seat.window)
        self.assertEqual(seat.phase, 0)

    def test_late_large_seat_uses_first_available_packet_at_60_hz(self):
        me = Car(0, 0, (0, -425, 17), (0, 930, 0), math.pi/2, 40.)
        other = replace(me, id=1, team=1)
        for lan in (False, True):
            seat = self.large_seat(5)
            self.session.brain.offer.reset_mock()
            with patch.object(seat.direct, "midpoint", wraps=seat.direct.midpoint) as mid:
                for tick in range(0, 96, 2):
                    seat.step(Frame(tick/120., me, (other,), (0, 0, 93), (0, 0, 0)), lan=lan)
            if lan:
                ticks = [round(c.args[3].time*120) for c in self.session.brain.offer.call_args_list]
                self.assertEqual(ticks[-6:], list(range(54, 96, 8)))
            else:
                self.session.brain.offer.assert_not_called()
            self.assertEqual([round(c.args[0].time*120) for c in mid.call_args_list][-6:],
                             list(range(50 if lan else 52, 96, 8)))

    def test_new_opportunity_reopens_a_held_decision_once_but_never_cancels_a_motor(self):
        from tests.match.test_match_opportunities import incoming
        client = self.create()
        seat = client.driver.seat
        self.motor.leap = self.motor.sequence = None
        self.motor.observe.return_value = None
        self.motor.act.return_value = Controls()
        f = incoming(1, 1)
        high = replace(f, time=1.+1/15, ball=(0, 1800, 850), velocity=(0, 0, 0))
        counts, skills = Counter(), Counter()
        seat.drive(f, counts, skills)
        self.assertGreater(seat.left, 1)
        seat.drive(high, counts, skills)
        self.assertEqual(seat.opportunity, "lift")
        self.assertEqual(counts["decisions"], 2)
        seat.drive(replace(high, time=1.+2/15), counts, skills)
        self.assertEqual(counts["decisions"], 2)
        self.motor.sequence = Mock()
        self.motor.sequence.active.return_value = True
        seat.drive(replace(f, time=1.+3/15), counts, skills)
        self.assertEqual(counts["decisions"], 2)

    def test_independent_fractional_braking(self):
        client = self.create()
        self.motor.refine.return_value = Controls(-.25)
        with patch.object(client.driver.seat, "drive", return_value=Controls(-.25)):
            physics = flat.Physics(velocity=flat.Vector3(600, 0, 0))
            pedals = [client.get_output(packet(1+i/120, physics=physics)).throttle for i in range(8)]
            self.assertEqual(pedals.count(-1.), 2)
            self.assertEqual(pedals.count(0.), 6)
