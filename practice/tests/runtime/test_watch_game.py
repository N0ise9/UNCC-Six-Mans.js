"""Exercise guard rails without connecting to a real game or launching Steam."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rlbot import flat
from tests.runtime.test_watch_bot import game, packet, trace, SESSION
import watch_game as w

MENU = b"Log: LoadMap: MENU_Main_p?closed\n"
LAN = b"Log: LoadMap: Stadium_P?game=TAGame.GameInfo_Soccar_TA?LAN?listen?GameTags=PlayerCount6\n"
WATCH = b"Log: LoadMap: Stadium_P?game=TAGame.GameInfo_Soccar_TA?noreplay?GameTags=PlayerCount8,UnlimitedTime\n"


def log_at(path, arena=MENU):
    path.write_bytes(b"Init: Command line: -rlbot RLBot_ControllerURL=127.0.0.1:23233\n"
                     b"EAC: bAntiCheatEnabled=(false)\n" + arena)
    return w.WatchLog(path)


class GuardTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "log"
        self.game = Mock(create_time=lambda: 0, is_running=lambda: True, net_connections=lambda **kw: [])
        self.stop = Mock(wait=lambda _: False, is_set=lambda: False)
        self.manager = Mock(packet=None)
        self.manager.rlbot_interface.is_connected = True

    def test_normal_game_lan_and_training_blocked_before_rlbot(self):
        with patch.object(w, "process", return_value=self.game), patch.object(w, "ensure_server_process") as server:
            for arena in (LAN, b"Log: LoadMap: Stadium_P?Freeplay\n", WATCH, MENU + b"DevNet: Browse: new\n",
                          MENU + b"EAC: bAntiCheatEnabled=(true)\n", MENU + b"Init: Command line: no-controller\n"):
                with self.assertRaises(w.Blocked):
                    w.ready(log_at(self.path, arena), self.stop)
            with patch.object(w, "hosting", return_value=True), self.assertRaises(w.Blocked):
                w.ready(log_at(self.path), self.stop)
            server.assert_not_called()

    def test_offline_exhibition_detected_and_invalidated_on_change(self):
        log = log_at(self.path)
        self.assertEqual(log.verify(self.game)[0], "menu")
        def append(data):
            with self.path.open("ab") as output:
                output.write(data)
        append(WATCH + b"MatchTypeClass=(MatchType_Offline_TA)\n")
        room = log.verify(self.game)
        self.assertEqual(room[0], "drill")
        append(WATCH)
        self.assertNotEqual(room, log.verify(self.game))
        append(LAN)
        with self.assertRaises(w.Blocked):
            log.verify(self.game)

    @patch.object(w, "report")
    @patch.object(w, "connected_to_game", return_value=True)
    @patch.object(w, "ensure_server_process", return_value=("server", SimpleNamespace(port=42, game_port=23233)))
    @patch.object(w, "exclusive", return_value=nullcontext())
    @patch("neural_watch.attempt")
    def test_private_request_observes_fresh_configuration_and_finishes_ten_attempts(self, generate, *_):
        log_at(self.path)
        generate.return_value = dict(trace(), generation=17, duration=2, success=True)
        monitor = Mock(packet=None)
        monitor.rlbot_interface.is_connected = True

        def start(config, **options):
            with self.path.open("ab") as output:
                output.write(WATCH)
            for index, player in enumerate(config.player_configurations):
                player.player_id = index + 900
            monitor.latest = flat.MatchConfiguration.unpack(config.pack())

        self.manager.start_match.side_effect = start
        frames = iter(range(100))

        def wait(_):
            if self.manager.start_match.called:
                monitor.packet = packet(monitor.latest, next(frames))
            return False

        self.stop.wait = wait
        observers = [nullcontext(self.manager), nullcontext(monitor)]
        with patch.object(w, "process", return_value=self.game), patch.object(w, "game_log", return_value=self.path), \
                patch.object(w, "observer", side_effect=observers):
            self.assertEqual(w.watch("flip_reset", 2, self.stop), 10)
        self.assertEqual(generate.call_count, 10)
        self.manager.start_match.assert_called_once()
        self.manager.stop_match.assert_not_called()
        monitor.stop_match.assert_called_once()
        self.assertTrue(monitor.set_game_state_parts.called)

    @patch.object(w, "connected_to_game", return_value=True)
    def test_stable_menu_and_no_active_packets_required(self, connected):
        log = log_at(self.path)
        def request():
            return w.request(self.manager, self.game, object(), log, "private", self.stop)
        def change(_):
            self.manager.packet = packet(game())
            return False
        self.stop.wait = change
        with self.assertRaises(w.Blocked):
            request()
        def skip(_):
            with self.path.open("ab") as output:
                output.write(LAN)
            return False
        self.manager.packet = None
        self.stop.wait = skip
        with self.assertRaises(w.Blocked):
            request()
        log = log_at(self.path)
        self.stop.wait = lambda _: False
        connected.return_value = False
        with self.assertRaises(w.Blocked):
            request()
        connected.return_value = True
        self.assertFalse(w.request(self.manager, self.game, object(), log, "private", Mock(wait=lambda _: True)))
        self.manager.start_match.assert_not_called()
        self.assertTrue(request())
        self.manager.start_match.assert_called_once_with("private", wait_for_start=False, ensure_server_started=False)

    @patch.object(w, "report")
    @patch.object(w, "exclusive", return_value=nullcontext())
    @patch.object(w, "connected_to_game", return_value=True)
    @patch.object(w, "ensure_server_process", return_value=("server", SimpleNamespace(port=42, game_port=23233)))
    def test_only_launch_if_closed(self, *_):
        with patch.object(w, "launch_game") as start, patch.object(w, "process", side_effect=[self.game, None, self.game]):
            for _ in range(2):
                self.assertEqual(w.ready(log_at(self.path), self.stop), ("server", 42, self.game))
            start.assert_called_once()

    @patch.object(w, "steam_game", return_value=Path("RocketLeague.exe"))
    @patch.object(w, "process", side_effect=[True, True, True, None])
    @patch.object(w.subprocess, "Popen")
    def test_launch_rechecks_game_and_passes_only_local_controller(self, launch, *_):
        with self.assertRaises(w.Blocked):
            w.launch_game()
        launch.assert_not_called()
        w.launch_game()
        args, kw = launch.call_args
        self.assertEqual(args[0], ["RocketLeague.exe", "-rlbot", "RLBot_ControllerURL=127.0.0.1:23233",
                                   "RLBot_PacketSendRate=240", "-nomovie"])
        self.assertFalse(kw.get("shell"))
        self.assertEqual(kw["env"]["SteamAppId"], "252950")


@patch.object(w, "connected_to_game", return_value=True)
@patch.object(w, "report")
class WatchSessionTests(TestCase):
    def setUp(self):
        self.manager = Mock(latest=game())
        self.manager.rlbot_interface.is_connected = True
        self.stop = Event()
        self.log = Mock()
        self.log.verify.return_value = "room"
        self.first = dict(trace(), generation=17, duration=2, success=False)
        self.generate = Mock(return_value=self.first)

    def run_session(self, times):
        def wait(_):
            now = next(times, None)
            if now is None:
                return True
            self.manager.packet = packet(self.manager.latest, now, flat.MatchPhase.Active)
            return False
        self.stop.wait = wait
        w.play(self.manager, object(), object(), self.log, "room", self.first, SESSION, self.stop, self.generate)

    def test_repeats_then_stops_only_its_own_match(self, report, _):
        self.run_session(iter(range(100)))
        self.assertEqual(self.generate.call_count, w.LIMIT - 1)
        self.assertEqual(report.call_args.kwargs["attempts"], w.LIMIT)
        self.manager.stop_match.assert_called_once()

    def test_on_clock_reset_neither_play_nor_stop_again(self, *_):
        with self.assertRaises(w.Blocked):
            self.run_session(iter([5, 1]))
        self.manager.set_game_state_parts.assert_called_once()
        self.manager.stop_match.assert_not_called()

    def test_new_map_prevents_stop(self, *_):
        self.log.verify.side_effect = ["room", "new"]
        self.run_session(iter([1]))
        self.manager.set_game_state_parts.assert_called_once()
        self.manager.stop_match.assert_not_called()

    def test_stop_before_roster_arrives(self, *_):
        self.run_session(iter([]))
        self.manager.set_game_state_parts.assert_not_called()
        self.manager.stop_match.assert_not_called()
