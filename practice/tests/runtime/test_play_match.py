"""Phase 2 launcher tests. All game, process and server dependencies stay local to mocks."""
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

import play_match as play
from lan_lineup import Opponent, key
from start import owns_report


class Launcher(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        (self.home/"match").mkdir()
        self.marker = self.home/"stop-host"
        self.log = self.home/"Launch.log"
        self.enterContext(patch.object(play, "HOME", self.home))
        self.enterContext(patch.object(play, "STOP", self.marker))
        self.enterContext(patch.object(play, "game_log", return_value=self.log))
        self.enterContext(patch.object(play, "sleep"))
        self.start = self.enterContext(patch.object(play, "start"))
        self.start.LOGS = self.home/"logs"
        self.start.match_enabled.return_value = True
        self.start.host_running.return_value = True
        self.start.owns_report.side_effect = owns_report
        self.child = self.start.start_lan.return_value
        self.child.pid = 5412
        self.child.poll.return_value = None
        self.available = self.enterContext(patch.object(play, "available", return_value=7123))
        self.verify = self.enterContext(patch.object(play, "verify_server"))
        self.server = self.enterContext(patch.object(play.local_server, "_running"))
        self.ready = self.enterContext(patch.object(play.local_server, "_ready"))
        self.ready.return_value.game_port = play.local_server.GAME_PORT
        self.connected = self.enterContext(patch.object(play, "connected_to_game", return_value=True))
        self.steam_game = self.enterContext(patch.object(play.watch_game, "steam_game"))
        self.launch = self.enterContext(patch.object(play.watch_game, "launch_game"))
        self.game = Mock(create_time=lambda: 0, is_running=lambda: True)
        self.running = {"steam.exe": Mock()}
        self.enterContext(patch.object(play.watch_game, "process", side_effect=self.running.get))
        self.printed = self.enterContext(patch("builtins.print"))

    def heartbeat(self, phase="waiting", pid=5412):
        (self.home/"match/play-status.json").write_text(json.dumps(
            dict(phase=phase, version=1, pid=pid, updatedAt=datetime.now(timezone.utc).isoformat())))

    def offline_game(self):
        self.running["rocketleague.exe"] = self.game
        self.log.write_bytes(b"Init: Command line: -rlbot RLBot_ControllerURL=127.0.0.1:23233\n"
                             b"EAC: bAntiCheatEnabled=(false)\n"
                             b"Log: LoadMap: Stadium_P?game=TAGame.GameInfo_Soccar_TA?LAN?listen\n")

    def test_check_is_read_only_even_if_steam_and_rlbot_are_closed(self):
        self.running.clear()
        self.server.return_value = None
        with patch("sys.argv", ["play_match.py", "check"]):
            play.main()
        self.verify.assert_called_once_with()
        self.steam_game.assert_called_once_with()
        self.available.assert_called_once_with(self.home)
        self.assertEqual(self.start.method_calls, [call.match_enabled()])
        self.launch.assert_not_called()
        self.ready.assert_not_called()
        self.assertEqual(list(self.home.rglob("*")), [self.home/"match"])

    def spectator_setup(self):
        self.available.return_value = None
        (self.home/"academy").mkdir()
        for folder in ("match", "academy"):
            (self.home/folder/"enabled").touch()
        bots = play.catalog(self.home, self.home/"empty")
        for name, size in (("Duel", 1), ("Trio", 3)):
            bots[key(name)] = Opponent(key(name), name, (size,))
        self.enterContext(patch.object(play, "catalog", return_value=bots))
        return self.home/"match/lan-teams.json"

    def test_verified_external_lineup_can_fill_teams_without_a_norm_snapshot(self):
        selection = self.spectator_setup()
        selection.write_text(json.dumps(dict(blue=key("psy/All-Star"), orange=key("Duel"))))
        self.offline_game()
        with patch("sys.argv", ["play_match.py", "check"]):
            play.main()
        self.assertIn("LAN lineup", self.printed.call_args.args[0])
        self.start.start_lan.assert_not_called()
        self.heartbeat("connected")
        play.begin()
        self.start.start_lan.assert_called_once_with()
        self.launch.assert_not_called()
        message = self.printed.call_args.args[0]
        self.assertIn("Each team's selected bot fills its open slots", message)
        self.assertIn("spectate with both teams empty for 30 seconds", message)
        self.assertNotIn("Phase 2 G", message)

    def test_missing_snapshot_never_bypasses_missing_or_incompatible_bot_requirements(self):
        selection = self.spectator_setup()
        for blue, orange in (("norm", key("Trio")), (key("Duel"), "norm"),
                             (key("Duel"), key("Trio")), (key("missing"), key("Trio")),
                             ("norm-99", key("Duel"))):
            selection.write_text(json.dumps(dict(blue=blue, orange=orange)))
            with self.subTest(blue=blue, orange=orange), self.assertRaises(RuntimeError):
                play.begin()
        self.start.start_lan.assert_not_called()
        self.launch.assert_not_called()

    def test_fail_before_watcher_if_any_prerequisite_is_missing(self):
        self.start.match_enabled.return_value = False
        with self.assertRaisesRegex(RuntimeError, "Academy"):
            play.begin()
        self.start.match_enabled.return_value = True
        self.available.return_value = None
        with self.assertRaisesRegex(RuntimeError, "snapshot"):
            play.begin()
        self.available.return_value = 40
        self.verify.side_effect = RuntimeError("checksum")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            play.begin()
        self.verify.side_effect = None
        self.steam_game.side_effect = FileNotFoundError()
        with self.assertRaisesRegex(RuntimeError, "Steam libraries"):
            play.begin()
        self.steam_game.side_effect = None
        self.ready.return_value.game_port = 22222
        with self.assertRaisesRegex(RuntimeError, "port"):
            play.begin()
        self.ready.return_value.game_port = play.local_server.GAME_PORT
        self.running.clear()
        with self.assertRaisesRegex(RuntimeError, "Start Steam"):
            play.begin()
        self.start.start_lan.assert_not_called()
        self.launch.assert_not_called()

    def test_existing_game_requires_its_own_offline_confirmation(self):
        self.offline_game()
        offline = self.log.read_bytes()
        for bad in (b"", offline.replace(b"false", b"true"), offline.replace(b"23233", b"23234")):
            self.log.write_bytes(bad)
            with self.assertRaisesRegex(RuntimeError, "offline"):
                play.begin()
        self.start.start_lan.assert_not_called()
        self.launch.assert_not_called()
        self.steam_game.assert_not_called()

    def test_reuse_compatible_game_and_active_watcher_without_game_actions(self):
        self.offline_game()
        self.heartbeat("playing")
        self.start.start_lan.return_value = None
        with patch.object(play.psutil, "pid_exists", return_value=True):
            play.begin()
        self.connected.assert_called_once_with(self.server.return_value, self.game)
        self.steam_game.assert_not_called()
        self.launch.assert_not_called()
        self.assertFalse(self.marker.exists())

    def test_start_waits_for_phase_two_before_launch_and_checks_connection(self):
        self.server.side_effect = [None, "server"]
        with patch.object(play.psutil, "Process") as process:
            self.heartbeat(pid=999)
            self.assertFalse(play._watching(self.child))
            process.return_value.children.return_value = [Mock(pid=999)]
            self.assertTrue(play._watching(self.child))
        self.heartbeat("stopped")
        self.assertFalse(play._watching(self.child))
        self.heartbeat()

        def launch():
            self.start.start_lan.assert_called_once_with()
            self.assertFalse(play._watching(self.child, connected=True))
            self.offline_game()
            self.heartbeat("connected")

        self.launch.side_effect = launch
        self.connected.side_effect = [False, True]
        play.begin()
        self.start.start_lan.assert_called_once_with()
        self.launch.assert_called_once_with()
        self.assertEqual(self.connected.call_count, 2)
        self.connected.assert_called_with("server", self.game)
        self.start.start_match.assert_not_called()
        self.start.start_academy.assert_not_called()

    def test_failed_or_stale_watcher_never_opens_the_game(self):
        self.child.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            play.begin()
        self.child.poll.return_value = None
        with patch.object(play, "monotonic", side_effect=[0, 0, 13]):
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                play.begin()
        self.launch.assert_not_called()

    def test_stop_writes_only_the_marker_and_waits_even_if_training_is_disabled(self):
        (self.home/"host.lock").touch()
        self.start.host_running.side_effect = [True, True, False]
        self.start.match_enabled.return_value = False
        play.stop()
        self.assertEqual(self.start.host_running.call_count, 3)
        self.assertTrue(self.marker.is_file())
        self.start.match_enabled.assert_not_called()
        self.available.assert_not_called()
        self.server.assert_not_called()
        self.start.start_lan.assert_not_called()
        self.launch.assert_not_called()
        self.assertEqual(list((self.home/"match").iterdir()), [])
