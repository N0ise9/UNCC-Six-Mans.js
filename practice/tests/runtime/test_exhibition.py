from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rlbot import flat

import exhibition
from lan import LanLog, hosting
from lan_stats import StatsFrame


def packet(tick, *, bot=False, phase=flat.MatchPhase.Active, score=0, team=0):
    return flat.GamePacket(
        match_info=flat.MatchInfo(frame_num=tick, seconds_elapsed=tick / 120, match_phase=phase),
        players=[flat.PlayerInfo(is_bot=bot, team=team, name="Norm" if bot else "Player")],
        teams=[flat.TeamInfo(0, score), flat.TeamInfo(1)],
        balls=[flat.BallInfo()],
    )


class LauncherTests(TestCase):
    def setUp(self):
        self.ready = self.enterContext(patch("exhibition.ready", return_value=True))

    def test_no_controller_leaves_human_room_untouched(self):
        self.ready.return_value = False
        manager = self.sequence(*(packet(i) for i in range(10)))
        self.ready.assert_called()
        manager.start_match.assert_not_called()

    def test_existing_session_is_never_launched_over(self):
        for name in ("RocketLeague.exe", "RLBotServer.exe"):
            with patch("exhibition.psutil.process_iter", return_value=[SimpleNamespace(info={"name": name})]), \
                    patch("exhibition.MatchManager") as manager, self.assertRaises(RuntimeError):
                exhibition.launch(host=False, epic=False)
            manager.assert_not_called()

    def test_host_only_waits_for_lan_without_launching_a_game_or_server(self):
        for epic in (True, False):
            with self.subTest(epic=epic), patch("exhibition.follow_lan") as follow, \
                    patch("exhibition.MatchManager") as manager, patch("exhibition.match") as make_game:
                exhibition.launch(host=True, epic=epic)
                follow.assert_called_once_with()
                manager.assert_not_called()
                make_game.assert_not_called()

    def sequence(self, *packets, team_size=2, host_name="Player", final=None):
        manager = Mock()
        session = exhibition.LanSession()
        with patch("builtins.print"):
            for i, frame in enumerate(packets):
                session.update(manager, frame, i * 0.25, team_size=team_size, host_name=host_name,
                               confirm=lambda: exhibition.roster(final or frame, team_size, host_name))
        return manager

    def test_only_add_one_norm_on_blue_and_keep_solo_host_team(self):
        manager = self.sequence(*(packet(t, team=1) for t in range(0, 200, 30)))
        manager.start_match.assert_called_once()
        args, kwargs = manager.start_match.call_args
        game = flat.MatchConfiguration.unpack(args[0].pack())
        self.assertEqual(game.existing_match_behavior, flat.ExistingMatchBehavior.ContinueAndSpawn)
        self.assertEqual(game.launcher, flat.Launcher.NoLaunch)
        self.assertFalse(kwargs["ensure_server_started"])
        car, human = game.player_configurations
        self.assertEqual((car.team, car.variety.agent_id), (0, "norm/practice"))
        self.assertIsInstance(human.variety, flat.Human)
        self.assertEqual(human.team, 1)
        self.assertTrue(exhibition.has_norm(packet(5, bot=True)))
        self.assertTrue(exhibition.has_norm(packet(5, bot=True, team=1)))
        self.assertFalse(exhibition.has_norm(packet(5, bot=True, team=1), 0))
        self.assertFalse(exhibition.has_norm(packet(5)))

    def test_never_spawn_into_a_stale_or_inactive_game_or_replace_a_bot(self):
        for before, after in [(packet(1), packet(1)), (packet(1), None),
                              (packet(1), packet(2, bot=True)), (packet(1), packet(2, phase=flat.MatchPhase.Ended))]:
            manager = self.sequence(before, after, after, after, after)
            manager.start_match.assert_not_called()

    def players(self, tick, *names):
        game = packet(tick)
        players = [flat.PlayerInfo(team=team, name=name, player_id=i + 10)
                   for i, (name, team) in enumerate(names)]
        return flat.GamePacket(match_info=game.match_info, players=players, teams=game.teams, balls=game.balls)

    def test_preserve_host_on_either_side_with_guests_in_different_packet_slots(self):
        for side in (0, 1):
            frames = [self.players(i, ("guest", 1 - side), ("Player", side), ("guest2", 1)) for i in range(7)]
            manager = self.sequence(*frames)
            manager.start_match.assert_called_once()
            cfg = flat.MatchConfiguration.unpack(manager.start_match.call_args.args[0].pack())
            car, host = cfg.player_configurations
            self.assertEqual(car.team, 0)
            self.assertIsInstance(host.variety, flat.Human)
            self.assertEqual(host.team, side)

    def test_never_displace_a_player_or_guess_the_local_team(self):
        with self.assertRaises(ValueError):
            exhibition.match(spawn=True)
        for players in ((("Player", 0), ("guest", 0), ("a", 1), ("b", 1)), (("Guest", 1),),
                        (("Player", 0), ("PLAYER", 1)), (("Player", 3),)):
            self.sequence(*(self.players(i, *players) for i in range(7))).start_match.assert_not_called()
        for settings in ({"team_size": None}, {"host_name": None}, {"team_size": 0}):
            self.sequence(*(packet(i) for i in range(7)), **settings).start_match.assert_not_called()

    def test_wait_again_if_any_slot_changes_or_fills_during_dispatch(self):
        frames = [packet(i) for i in range(7)]
        changed = [packet(i, team=i % 2) for i in range(7)]
        self.sequence(*changed).start_match.assert_not_called()
        final = self.players(8, ("Player", 0), ("guest", 0))
        self.sequence(*frames, final=final).start_match.assert_not_called()
        full = [self.players(i, ("Player", 0), ("guest", 0), ("a", 1), ("b", 1)) for i in range(5)]
        self.sequence(*full, *[packet(i) for i in range(5, 11)]).start_match.assert_called_once()

    def test_every_possible_room_occupancy_only_uses_a_free_slot(self):
        for capacity in range(1, 5):
            for blue in range(capacity + 1):
                for orange in range(capacity + 1):
                    seats = [0] * blue + [1] * orange
                    players = [("Player" if n == 0 else f"peer{n}", team) for n, team in enumerate(seats)]
                    frames = [self.players(i, *players) for i in range(6)]
                    manager = self.sequence(*frames, team_size=capacity)
                    if not seats or min(blue, orange) == capacity:
                        manager.start_match.assert_not_called()
                        continue
                    manager.start_match.assert_called_once()
                    game = flat.MatchConfiguration.unpack(manager.start_match.call_args.args[0].pack())
                    norm, host = game.player_configurations
                    self.assertEqual(norm.team, 0 if blue <= orange else 1)
                    self.assertLess(seats.count(norm.team), capacity)
                    self.assertEqual(host.team, seats[0])

    def test_orange_confirmation_also_prevents_duplicate_spawn(self):
        self.sequence(packet(1, bot=True, team=1), *(packet(i) for i in range(2, 12))).start_match.assert_not_called()

    def test_repeat_on_three_matches_including_missing_scoreboard(self):
        start = [packet(i) for i in range(10, 200, 30)]
        manager = self.sequence(*start, packet(700, bot=True), packet(900, phase=flat.MatchPhase.Ended),
                                *start, packet(800, bot=True), *start, packet(900, bot=True))
        self.assertEqual(manager.start_match.call_count, 3)
        for call in manager.start_match.call_args_list:
            self.assertEqual(call.args[0].player_configurations[0].team, 1)

    def test_no_duplicate_across_goal_kickoff_pause_or_reconnect(self):
        manager = self.sequence(packet(40, bot=True), packet(300, phase=flat.MatchPhase.GoalScored),
                                packet(350, phase=flat.MatchPhase.Replay), packet(360, phase=flat.MatchPhase.Paused),
                                packet(400, phase=flat.MatchPhase.Kickoff), None,
                                *(packet(t, score=1) for t in range(410, 700, 30)))
        manager.start_match.assert_not_called()

    def test_no_duplicate_if_roster_confirmation_is_late(self):
        manager = self.sequence(*(packet(i * 30) for i in range(150)), packet(4600, bot=True))
        manager.start_match.assert_called_once()

    def test_protected_or_unknown_game_never_subscribes_to_a_room(self):
        manager = Mock(packet=packet(1))
        log = Mock()
        log.practice_mode.return_value = False
        with patch("exhibition.STOP") as stop, patch("exhibition.StatsObserver") as stats, \
                patch("builtins.print"):
            stop.exists.return_value = False
            exhibition.watch_room(manager, Mock(), log)
        stats.assert_not_called()
        manager.start_match.assert_not_called()

    def test_recheck_three_players_in_doubles_after_stale_orange_confirmation(self):
        stats = StatsFrame("new", "arena_p", (("Player", 0), ("Guest1", 1), ("Guest2", 1)), 5, 1)
        stale = packet(600, bot=True, team=1)
        source = packet(1)

        def occupied(players):
            return flat.GamePacket(match_info=source.match_info, teams=source.teams, balls=source.balls,
                                   players=[flat.PlayerInfo(name=name, team=team, player_id=i + 1)
                                            for i, (name, team) in enumerate(players)])

        current = occupied(stats.players)
        self.assertFalse(exhibition.same_roster(stats, stale, "arena_p"))
        self.assertFalse(exhibition.same_roster(stats, current, "different_p"))
        self.assertTrue(exhibition.same_roster(stats, current, "arena_p"))
        lineup = exhibition.roster(current, 2, "Player")
        self.assertEqual((lineup.host, lineup.slot), (0, 0))
        full = occupied((*stats.players, ("Guest3", 0)))
        self.assertFalse(exhibition.same_roster(stats, full, "arena_p"))
        self.assertIsNone(exhibition.roster(full, 2, "Player"))

    def test_watcher_joins_once_per_verified_map_even_if_the_clock_keeps_advancing(self):
        manager = Mock()
        teams = Mock(match=True, choices=("norm", "norm"))
        teams.prepare.side_effect = lambda sides, *args, **kwargs: exhibition.seats(sides)
        teams.unchanged.return_value = True
        # An exhibition, a stale log after leaving the room, two hosted maps.
        maps = [None] * 10 + [1] * 20 + [2] * 10
        log = Mock(port=7777, team_size=2, host_name="Player", guest_joins=0, arena="arena_p", bots_off=True)
        log.arrivals.return_value = (0, [])
        requests = []
        manager.start_match.side_effect = lambda *a, **kw: requests.append(manager.packet.match_info.frame_num)

        def poll(i):
            # Stale confirmation from the preceding game while the host is alone.
            manager.packet = packet(i, bot=i in (10, 11, 30, 31))
            return i >= len(maps)

        with patch("exhibition.enabled", return_value=True), \
                patch("exhibition.STOP") as stop, patch("exhibition.hosting") as active, \
                patch("exhibition.connected_to_game", return_value=True), patch("exhibition.StatsObserver") as stats, \
                patch("exhibition.sleep"), patch("builtins.print"), patch("exhibition.monotonic") as now:
            stats.return_value.start.return_value.current.return_value = StatsFrame(
                "this-match", "arena_p", (("Player", 0),), 5, 3)
            indexes = iter(range(1, len(maps) + 1))
            poll(0)
            log.current.side_effect = lambda: maps[manager.packet.match_info.frame_num]
            stop.exists.side_effect = lambda: manager.packet.match_info.frame_num >= len(maps)
            exhibition.sleep.side_effect = lambda _: poll(next(indexes))
            active.side_effect = lambda game, port: port == 7777 and manager.packet.match_info.frame_num >= 20
            now.side_effect = lambda: manager.packet.match_info.frame_num * 0.2
            exhibition.watch_room(manager, Mock(), log, teams=teams)
        self.assertEqual(len(requests), 2)
        self.assertTrue(20 <= requests[0] < 30 <= requests[1] < 40)
        self.assertEqual([call.args for call in teams.sent.call_args_list],
                         [(call.args[0], True) for call in manager.start_match.call_args_list])
        for call in manager.start_match.call_args_list:
            players = call.args[0].player_configurations
            self.assertEqual([p.team for p in players], [0, 1, 1, 0])
            self.assertIsInstance(players[-1].variety, flat.Human)


class LanLogTests(TestCase):
    LOAD = "Log: LoadMap: Park_Night_P?Game=TAGame.GameInfo_Soccar_TA?Playtest?Lan?Listen?GameTags=PlayerCount4"
    LAN = "ScriptLog: MatchTypeClass=(MatchType_Lan_TA)"

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "Launch.log"
        self.log = LanLog(self.path)

    def append(self, *lines):
        with self.path.open("a", encoding="utf-8") as file:
            for line in lines:
                file.write(line + "\n")
        return self.log.current()

    def test_wait_for_host_confirmation_and_distinguish_repeat_map(self):
        self.assertIsNone(self.log.current())
        self.assertIsNone(self.append("[0010.12] " + self.LOAD))
        first = self.append("[0010.78] " + self.LAN)
        self.assertTrue(first)
        self.assertEqual(self.log.current(), first)
        self.assertEqual(self.append("[0020.00] Log: unrelated line"), first)
        self.assertIsNone(self.append("[0321.45] " + self.LOAD))
        second = self.append("[0321.98] " + self.LAN)
        self.assertTrue(second)
        self.assertNotEqual(first, second)
        self.assertIsNone(self.append("[0325.88] Log: LoadMap: MENU_Main_p?closed"))

    def test_reject_lan_client_exhibition_and_non_soccar_games(self):
        for i, invalid in enumerate((
            self.LOAD.replace("?Listen", ""),
            self.LOAD.replace("?Lan", ""),
            self.LOAD.replace("GameInfo_Soccar_TA", "GameInfo_Hoops_TA"),
        )):
            with self.subTest(load=invalid):
                self.assertIsNone(self.append(f"[00{i}0.00] " + invalid, f"[00{i}0.51] " + self.LAN))
        self.assertIsNone(self.append("[0120.10] " + self.LOAD,
                                      "[0120.84] ScriptLog: MatchTypeClass=(MatchType_Offline_TA)"))

    def test_replaced_log_does_not_inherit_an_earlier_host(self):
        self.assertTrue(self.append("[0050.10] " + self.LOAD, "[0050.73] " + self.LAN))
        self.path.write_text("[0000.51] Log: LoadMap: MENU_Main_p\n", encoding="utf-8")
        self.assertIsNone(self.log.current())

    def test_fragmented_log_and_browse_to_menu_on_custom_port(self):
        self.assertIsNone(self.append("[0007.10] " + self.LOAD,
                                     "[0007.51] DevNet: TcpNetDriver_1 TcpNetDriver listening on port 7788"))
        with self.path.open("a", encoding="utf-8") as file:
            file.write("[0007.66] " + self.LAN[:20])
        self.assertIsNone(self.log.current())
        self.assertTrue(self.append(self.LAN[20:]))
        self.assertEqual(self.log.port, 7788)
        self.assertIsNone(self.append("[0012.40] DevNet: Browse: MENU_Main_p"))

    def test_closed_or_unverifiable_host_socket_blocks_stale_log(self):
        game = Mock()
        game.net_connections.return_value = [SimpleNamespace(laddr=SimpleNamespace(port=7788))]
        self.assertTrue(hosting(game, 7788))
        self.assertFalse(hosting(game, 7777))
        game.net_connections.return_value = []
        self.assertFalse(hosting(game, 7788))
        game.net_connections.side_effect = PermissionError
        self.assertFalse(hosting(game, 7788))
