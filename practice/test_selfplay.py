from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rlbot import flat

from exhibition import Change, LanManager, SelfPlay, lan_match, watch_room
from lan_stats import StatsFrame


def frame(players=(), stable=30, now=100, guid="match"):
    return StatsFrame(guid, "arena_p", tuple(sorted(players)), now, stable)


def roster(config, *people, skip=(), extra=()):
    players = [flat.PlayerInfo(name=p.variety.name, player_id=p.player_id, is_bot=True, team=p.team)
               for i, p in enumerate(config.player_configurations)
               if i not in skip and isinstance(p.variety, flat.CustomBot)]
    players.extend(flat.PlayerInfo(name=name, player_id=i + 100, is_bot=False, team=team)
                   for i, (name, team) in enumerate(people))
    players.extend(extra)
    return flat.GamePacket(players=players, match_info=flat.MatchInfo(match_phase=flat.MatchPhase.Active))


class SelfPlayTests(TestCase):
    def setUp(self):
        self.ready = self.enterContext(patch("exhibition.ready", return_value=True))
        self.log = SimpleNamespace(guest_joins=0, host_name="Local", team_size=2, arena="arena_p",
                                   bots_off=True, webport=49126, port=7777, practice_mode=lambda *_: True)
        self.plan = SelfPlay(self.log)
        self.config = lan_match((0, 1, 0, 1))
        for i, c in enumerate(self.config.player_configurations):
            c.player_id = i + 1

    def choose(self, packet=None, stable=30, now=100, config=None):
        players = [(p.name, p.team) for p in packet.players] if packet else []
        return self.plan.plan(self.log, frame(players, stable, now), packet, config or self.config, now)

    def start_trios(self):
        self.log.team_size = 3
        self.config = lan_match((0, 1) * 3)
        for i, car in enumerate(self.config.player_configurations):
            car.player_id = i + 1
        self.plan = SelfPlay(self.log)
        change = self.choose()
        self.assertEqual(change, Change((0, 1) * 3, None))
        self.plan.sent(change)

    def aliased_trios(self, *people, confirmed=6):
        bots = [flat.PlayerInfo(name=f"Norm ({i + 1})", team=p.team, is_bot=True,
                                player_id=p.player_id if i < confirmed else 0)
                for i, p in enumerate(self.config.player_configurations) if i >= len(people)]
        return roster(self.config, *people, skip=range(6), extra=bots)

    def test_unconfirmed_bot_names_and_ids_never_turn_into_a_guest_during_spawn(self):
        self.start_trios()
        for second, confirmed in enumerate((0, 1, 3, 6, 0, 5, 6), start=1):
            with self.subTest(confirmed=confirmed):
                packet = self.aliased_trios(confirmed=confirmed)
                self.assertIsNone(self.choose(packet, stable=second, now=100 + second))
                self.assertEqual(self.plan.humans, 0)
        self.assertTrue(self.plan.active)

    def test_previous_four_car_configuration_cannot_clear_six_new_bots(self):
        previous = self.config
        self.start_trios()
        packet = roster(self.config)
        self.assertIsNone(self.choose(packet, stable=1, config=previous))
        self.assertEqual(self.plan.humans, 0)
        self.assertIsNone(self.choose(packet, stable=2, config=self.config))
        self.log.guest_joins += 1
        self.assertEqual(self.choose(packet, stable=3, config=self.config), Change((), None))

    def test_human_teams_must_agree_even_when_bot_names_differ_across_feeds(self):
        self.start_trios()
        packet = self.aliased_trios(("Local", 0))
        others = [(p.variety.name, p.team) for p in self.config.player_configurations[1:]]
        for name, team in (("Local", 1), ("Someone else", 0)):
            self.assertIsNone(self.plan.plan(self.log, frame(others + [(name, team)]), packet, self.config, 100))
        self.assertEqual(self.plan.plan(self.log, frame(others + [("Local", 0)]), packet, self.config, 100),
                         Change((1,), 0))

    def test_refreshes_stale_assignment_without_another_spawn_or_server_launch(self):
        old = self.config
        self.start_trios()
        manager = LanManager(23234)
        manager.remember(old)
        responses = iter((old, self.config))

        def respond(reader, port):
            self.assertEqual(port, 23234)
            reader.rlbot_interface.match_config_handlers[0](next(responses))

        with patch("exhibition.MatchManager.start_match") as send, patch("exhibition.monotonic") as clock, \
                patch("exhibition.subscribe", side_effect=respond) as subscribe:
            clock.return_value = 10
            manager.start_match(self.config)
            self.assertIs(manager.configuration(), old)
            subscribe.assert_not_called()
            clock.return_value = 11
            self.assertIs(manager.configuration(), old)
            clock.return_value = 12
            self.assertIs(manager.configuration(), self.config)
            clock.return_value = 16
            self.assertIs(manager.configuration(), self.config)
            self.assertEqual(subscribe.call_count, 2)
            send.assert_called_once_with(self.config, wait_for_start=False, ensure_server_started=False)

    def test_stats_only_bot_aliases_do_not_dismantle_pending_or_confirmed_trios(self):
        self.start_trios()
        seats = [(f"Car {i}", i % 2) for i in range(6)]
        packet = roster(self.config)
        for now, old in ((101, None), (102, packet), (103, None)):
            if old:
                self.assertIsNone(self.choose(old, now=now - 0.5))
                self.assertTrue(self.plan.active)
            self.assertIsNone(self.plan.plan(self.log, frame(seats, 1, now), old, self.config, now))
            self.assertEqual(self.plan.humans, 0)
        self.assertTrue(self.plan.active)

    def test_verified_human_still_gets_a_slot_among_renamed_bots(self):
        for name, expected in (("Remote", Change((1,), None)), ("LOCAL", Change((1,), 0))):
            with self.subTest(name=name):
                self.start_trios()
                self.assertIsNone(self.choose(self.aliased_trios(), now=101))
                self.assertTrue(self.plan.active)
                joined = self.aliased_trios((name, 0))
                self.assertEqual(self.choose(joined, stable=0.5, now=102), expected)
                self.assertEqual(self.plan.humans, 1)

    def test_guest_login_releases_aliased_trios_even_without_game_packets(self):
        self.start_trios()
        self.assertIsNone(self.choose(self.aliased_trios(), now=101))
        seats = [(f"Car {i}", i % 2) for i in range(6)]
        self.log.guest_joins += 1
        self.assertEqual(self.plan.plan(self.log, frame(seats, 1, 102), None, self.config, 102),
                         Change((), None))

    def test_verified_host_reclaims_their_team_without_matching_bot_display_names(self):
        self.start_trios()
        self.assertIsNone(self.choose(self.aliased_trios(), now=101))
        seats = [(f"Car {i}", i % 2) for i in range(5)] + [("LOCAL", 1)]
        change = self.plan.plan(self.log, frame(seats, 1, 102), None, self.config, 102)
        self.assertIsNotNone(change)
        self.assertEqual(change.host, 1)
        self.assertLessEqual(len(change.teams), 1)

    def test_continuous_empty_countdown_and_exactly_one_process_for_each_room_size(self):
        for size in range(1, 5):
            self.log.team_size = size
            self.plan = SelfPlay(self.log)
            self.assertIsNone(self.choose(stable=29.99))
            size = min(size, 3)
            change = self.choose()
            self.assertEqual(change, Change((0, 1) * size, None))
            self.plan.sent(change)
            self.assertIsNone(self.choose(stable=80, now=150))
            cfg = flat.MatchConfiguration.unpack(lan_match(*change).pack())
            self.assertEqual(cfg.launcher, flat.Launcher.NoLaunch)
            self.assertEqual(cfg.existing_match_behavior, flat.ExistingMatchBehavior.ContinueAndSpawn)
            clients = [p.variety for p in cfg.player_configurations]
            self.assertEqual(len({bot.name for bot in clients}), size * 2)
            self.assertEqual([bool(bot.run_command) for bot in clients], [True] + [False] * (size * 2 - 1))
            env = {v.name: v.value for v in clients[0].environment}
            self.assertEqual(env["NORM_CARS"], str(size * 2))

    def test_no_controller_leaves_slots_open_and_existing_fleet_can_still_yield(self):
        self.ready.return_value = False
        self.assertIsNone(self.choose(stable=70))
        self.assertIsNone(self.choose(roster(self.config)))
        joined = roster(self.config, ("Local", 1), skip=(1,))
        self.assertEqual(self.choose(joined), Change((), 1))
        with self.assertRaises(ValueError):
            lan_match((0, 1) * 4)

    def test_keep_first_bot_team_when_host_spectates_and_never_use_a_name_alone(self):
        one = lan_match((1,))
        self.assertIsNone(self.choose(roster(one, ("Local", 0)), config=one))
        self.assertIsNone(self.choose(roster(one), stable=29, config=one))
        self.assertEqual(self.choose(roster(one), config=one), Change((1, 0, 1, 0), None))
        self.assertIsNone(self.choose(roster(one, ("Norm", 1), skip=(0,)), config=one))
        self.assertIsNone(self.choose(roster(one), config=self.config))

    def test_cancel_stale_wrong_map_incomplete_or_unverified_occupancy(self):
        self.assertIsNone(self.plan.plan(self.log, None, None, self.config, 90))
        for field, invalid in (("arena", "other"), ("team_size", 0), ("host_name", None)):
            with patch.object(self.log, field, invalid):
                self.assertIsNone(self.choose())
        self.assertIsNone(self.plan.plan(self.log, frame(), roster(self.config), self.config, 100))
        with patch.object(self.log, "bots_off", False):
            self.assertIsNone(self.plan.plan(self.log, frame([("Local", 1)]), None, None, 110))
        self.assertEqual(self.plan.plan(self.log, frame([("Local", 1)]), None, None, 112), Change((0,), 1))

    def test_human_join_honors_host_and_guests_and_releases_even_the_last_car_when_full(self):
        for people, expected in (
            ([("Local", 0)], Change((1,), 0)),
            ([("Local", 1)], Change((0,), 1)),
            ([("Remote", 0)], Change((1,), None)),
            ([("Remote", 0), ("Local", 1)], Change((0,), 1)),
            ([("Remote", 0), ("Local", 1), ("A", 1), ("B", 0)], Change((), 1)),
        ):
            self.plan = SelfPlay(self.log)
            self.assertIsNone(self.choose(roster(self.config)))
            joined = roster(self.config, *people, skip=range(len(people)))
            self.assertIsNone(self.choose(joined, stable=0.1))
            change = self.choose(joined, stable=0.3)
            self.assertEqual(change, expected)
            self.plan.sent(change)
            self.assertIsNone(self.choose(joined))
            cfg = flat.MatchConfiguration.unpack(lan_match(*change).pack())
            humans = [c.team for c in cfg.player_configurations if isinstance(c.variety, flat.Human)]
            self.assertEqual(humans, [] if expected.host is None else [expected.host])

    def test_guest_login_opens_both_teams_then_keeps_one_opponent(self):
        self.assertIsNone(self.choose(roster(self.config)))
        self.log.guest_joins += 1
        release = self.choose(roster(self.config), now=110)
        self.assertEqual(release, Change((), None))
        self.plan.sent(release)
        no_cars = lan_match(())
        self.assertIsNone(self.choose(roster(no_cars), now=111, config=no_cars))
        self.assertEqual(self.choose(roster(no_cars, ("Peer", 0)), now=113, config=no_cars), Change((1,), None))

    def test_guest_before_countdown_or_while_last_car_blocks_a_duel(self):
        self.log.guest_joins += 1
        self.assertIsNone(self.choose(now=100))
        self.assertIsNone(self.choose(now=129.9))
        self.assertEqual(self.choose(now=130), Change((0, 1, 0, 1), None))
        self.log.team_size = 1
        one = lan_match((0,), 1)
        self.assertIsNone(self.choose(roster(one, ("Local", 1)), config=one))
        self.log.guest_joins += 1
        release = self.choose(roster(one, ("Local", 1)), config=one, now=135)
        self.assertEqual(release, Change((), 1))
        self.plan.sent(release)
        none = lan_match((), 1)
        self.assertIsNone(self.choose(roster(none, ("Local", 1)), now=138, config=none))
        self.assertIsNone(self.choose(roster(none, ("Local", 1), ("Peer", 0)), now=139, config=none))

    def test_missing_configured_car_can_stop_packets_but_does_not_hide_human_join(self):
        previous = roster(self.config)
        self.assertIsNone(self.choose(previous))
        current = frame([("Local", 0), ("Norm 2", 1), ("Norm 3", 0), ("Norm 4", 1)], stable=0.5)
        self.assertIsNone(self.plan.plan(self.log, current, previous, self.config, 100.1))
        self.assertEqual(self.plan.plan(self.log, current, previous, self.config, 100.5), Change((1,), 0))

    def test_watch_rechecks_before_dispatch_and_closes_observer(self):
        for final in (None, frame(), frame([("Peer", 0)]), frame(guid="rematch")):
            manager = Mock(packet=None)
            self.log.current = Mock(return_value="room")
            with patch("exhibition.STOP") as stop, patch("exhibition.hosting", return_value=True), \
                    patch("exhibition.connected_to_game", return_value=True), patch("exhibition.sleep"), \
                    patch("builtins.print"), patch("exhibition.StatsObserver") as observer:
                stop.exists.side_effect = [False, False, True]
                live = observer.return_value.start.return_value
                live.current.side_effect = [frame(), final]
                watch_room(manager, Mock(), self.log)
            live.stop.assert_called_once()
            self.assertEqual(manager.start_match.call_count, int(final == frame()))
            if final == frame():
                self.assertEqual(manager.start_match.call_args.kwargs,
                                 dict(ensure_server_started=False, wait_for_start=False))
