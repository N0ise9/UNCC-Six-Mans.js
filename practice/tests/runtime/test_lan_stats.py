import json
from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import psutil

from lan_stats import StatsObserver, _messages, _owned


def update(*players, guid="1" * 32, arena="Arena_P", **flags):
    game = {"Teams": [{"TeamNum": 0}, {"TeamNum": 1}], "bReplay": False, "bHasWinner": False,
            "Arena": arena, "TimeSeconds": 300, **flags}
    data = {"MatchGuid": guid, "Players": list(players), "Game": game}
    return json.dumps({"Event": "UpdateState", "Data": json.dumps(data)}).encode()


class OccupancyTests(TestCase):
    def setUp(self):
        self.observer = StatsObserver(Mock(), 49126)
        self.addCleanup(self.observer.stop)

    def read(self, at, data=None):
        with patch("lan_stats.monotonic", return_value=at):
            if data is not None:
                self.observer._observe(data, at)
            return self.observer.current()

    def test_empty_timer_requires_continuous_evidence_even_between_manager_polls(self):
        for step in range(121):
            frame = self.read(step / 4, update())
            self.assertEqual(frame.empty_seconds, step / 4)
        self.assertEqual(frame.arena, "arena_p")
        self.assertEqual(frame.players, ())
        self.assertEqual(frame.player_ids, ())
        self.assertEqual(frame.guid, "1" * 32)
        self.assertEqual(frame.empty_seconds, 30)
        guest = {"Name": "Guest", "TeamNum": 0, "bHasCar": False}
        self.observer._observe(update(guest), 30.01)
        self.assertEqual(self.read(30.02, update()).empty_seconds, 0)
        self.assertIsNone(self.read(30.03, b'{"Event":"PlayerJoined"}'))
        self.assertEqual(self.read(30.04, update()).empty_seconds, 0)

    def test_stable_roster_includes_each_player_and_resets_on_team_swap(self):
        one, two = {"Name": "A", "TeamNum": 0}, {"Name": "B", "TeamNum": 1}
        self.read(1, update(two, one))
        both = self.read(1.2, update(one, two))
        self.assertAlmostEqual(both.stable_seconds, 0.2)
        self.assertEqual(both.players, (("A", 0), ("B", 1)))
        self.assertEqual(both.empty_seconds, 0)
        self.assertEqual(self.read(1.3, update(one, {**two, "TeamNum": 0})).stable_seconds, 0)
        self.assertEqual(self.read(1.4, update(one)).stable_seconds, 0)
        self.assertGreater(self.read(1.5, update(one)).stable_seconds, 0)

    def test_primary_ids_follow_sorted_players_without_dropping_unidentified_seats(self):
        first = {"Name": "A", "TeamNum": 1, "PrimaryId": "Steam|76561198000000002|0"}
        middle = {"Name": "B", "TeamNum": 0, "bHasCar": False}
        last = {"Name": "C", "TeamNum": 0, "PrimaryId": "Steam|76561198000000001|0"}
        self.read(1, update(last, first, middle))
        frame = self.read(1.2, update(middle, last, first))
        self.assertEqual(frame.players, (("A", 1), ("B", 0), ("C", 0)))
        self.assertEqual(frame.player_ids, (first["PrimaryId"], "", last["PrimaryId"]))
        self.assertAlmostEqual(frame.stable_seconds, 0.2)

    def test_identity_change_restarts_stability_even_if_name_and_team_are_unchanged(self):
        player = {"Name": "Visitor", "TeamNum": 0}
        old = {**player, "PrimaryId": "Steam|76561198000000001|0"}
        new = {**player, "PrimaryId": "Steam|76561198000000002|0"}
        self.read(1, update(old))
        self.assertGreater(self.read(1.1, update(old)).stable_seconds, 0)
        replacement = self.read(1.2, update(new))
        self.assertEqual(replacement.player_ids, (new["PrimaryId"],))
        self.assertEqual(replacement.stable_seconds, 0)
        self.assertGreater(self.read(1.3, update(new)).stable_seconds, 0)
        unidentified = self.read(1.4, update(player))
        self.assertEqual(unidentified.player_ids, ("",))
        self.assertEqual(unidentified.stable_seconds, 0)
        self.assertEqual(unidentified.empty_seconds, 0)

    def test_match_identity_and_timeout_must_not_carry_empty_time_across_rooms(self):
        self.read(1, update())
        self.assertIsNone(self.read(1.26))
        self.assertEqual(self.read(1.3, update()).empty_seconds, 0)
        self.assertEqual(self.read(1.4, update(guid="2" * 32)).empty_seconds, 0)
        self.assertEqual(self.read(1.5, update(guid="2" * 32, arena="Other_P")).empty_seconds, 0)
        self.observer.stop()
        self.assertIsNone(self.read(1.6))

    def test_invalid_packets_replay_and_match_end_break_the_timer(self):
        for raw in (b"{", b'{"Event":"UpdateState","Data":"{}"}', update(guid="0" * 32), update(arena=""),
                    update({"TeamNum": 0}), update({"Name": "Guest", "TeamNum": False}), update(None),
                    update(Teams=[{"TeamNum": 0}] * 2), update(bReplay=True), update(bHasWinner=True),
                    b'{"Event":"MatchDestroyed"}', b'{"Event":"GoalReplayStart"}'):
            with self.subTest(raw=raw):
                self.read(2, update())
                self.assertIsNone(self.read(2.1, raw))
                self.assertEqual(self.read(2.2, update()).empty_seconds, 0)

    def test_only_the_games_loopback_endpoint_and_exact_connection_are_accepted(self):
        game = Mock()
        game.name.return_value = "RocketLeague.exe"
        endpoint = SimpleNamespace(ip="0.0.0.0", port=49126)
        peer = ("127.0.0.1", 32100)
        game.net_connections.return_value = [
            SimpleNamespace(status=psutil.CONN_LISTEN, laddr=endpoint, raddr=()),
            SimpleNamespace(status=psutil.CONN_ESTABLISHED, laddr=endpoint, raddr=peer),
        ]
        self.assertTrue(_owned(game, 49126))
        self.assertTrue(_owned(game, 49126, peer))
        self.assertFalse(_owned(game, 49126, ("127.0.0.1", 12345)))
        self.assertFalse(_owned(game, 49125))
        endpoint.ip = "192.0.2.10"
        self.assertFalse(_owned(game, 49126))
        game.is_running.return_value = False
        self.assertFalse(_owned(game, 49126))

    @patch("lan_stats.socket.socket")
    def test_port_owner_must_still_be_the_game_before_sending_a_handshake(self, socket_factory):
        sock = socket_factory.return_value.__enter__.return_value
        with patch("lan_stats._owned", side_effect=[True, False]), \
                patch.object(self.observer._stop, "wait", side_effect=lambda _: self.observer._stop.set()):
            self.observer._run()
        sock.connect.assert_called_once_with(("127.0.0.1", 49126))
        sock.sendall.assert_not_called()
        self.assertIsNone(self.observer.current())

    @patch("lan_stats.os.urandom", return_value=b"the sample nonce")
    def test_read_fragmented_websocket_message_and_reject_incorrect_server(self, nonce):
        # RFC 6455 handshake test vector.
        headers = (b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                   b"Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n")
        data = update()
        frames = b"\x01\x02" + data[:2] + b"\x80\x7e" + (len(data) - 2).to_bytes(2, "big") + data[2:] + b"\x88\x00"
        sock = Mock()
        self.assertEqual(list(_messages(sock, BytesIO(headers + frames), 49126)), [data])
        sock.sendall.assert_called_once()
        self.assertIn(b"Host: 127.0.0.1:49126", sock.sendall.call_args.args[0])
        with self.assertRaises(ValueError):
            list(_messages(sock, BytesIO(headers.replace(b"s3pP", b"1234") + frames), 49126))
        with self.assertRaises(ValueError):
            list(_messages(sock, BytesIO(headers + b"\x81\x7f" + b"\xff" * 8), 49126))
