"""Exercise full mixed LAN lineups without issuing RLBot commands."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rlbot import flat

from exhibition import MatchFill, lan_match, watch_room
from tests.runtime.test_selfplay import frame, roster


def config(sides=(), host=None):
    cfg = lan_match(sides, host)
    for i, seat in enumerate(cfg.player_configurations, 1):
        seat.player_id = i
    return cfg


def stats(packet, stable=3):
    players = [(p.name, p.team) for p in packet.players]
    humans = {p.name for p in packet.players if not p.is_bot}
    live = frame(players, stable)
    return replace(live, player_ids=tuple(n if n in humans else "" for n, _ in live.players))


class MatchFillTests(TestCase):
    def setUp(self):
        self.events = []
        self.log = SimpleNamespace(guest_joins=0, team_size=3, host_name="Home", arena="arena_p", bots_off=True,
                                   port=7777, webport=49126, current=lambda: "map", practice_mode=lambda *_: True,
                                   seated_guests=lambda ids: all(i.startswith("Peer") for i in ids),
                                   arrivals=lambda since: (len(self.events), self.events[since:]))
        self.lineup = Mock(match=True, choices=("norm", "norm"), warning=None)
        self.lineup.owns.return_value = False
        self.lineup.unchanged.return_value = True
        self.fill = MatchFill(self.log, self.lineup)
        self.enterContext(patch("exhibition.monotonic", return_value=100))

    def observe(self, cfg, *people, now=100, stable=3, skip=(), packet=True):
        current = roster(cfg, *people, skip=skip)
        return self.fill.plan(self.log, stats(current, stable), current if packet else None, cfg, now)

    def test_all_openings_for_each_host_side_and_spectators(self):
        for size in (1, 2, 3):
            self.log.team_size = size
            for blue, orange, host in product(range(size+1), range(size+1), (None, 0, 1)):
                if host is not None and not (blue, orange)[host]:
                    continue
                people = [("Home" if t == host and i == 0 else f"Peer{t}{i}", t)
                          for t, count in enumerate((blue, orange)) for i in range(count)]
                for packet in (False, True):
                    with self.subTest(size=size, blue=blue, orange=orange, host=host, packet=packet):
                        self.fill = MatchFill(self.log, self.lineup)
                        change = self.observe(config(), *people, packet=packet, stable=30)
                        if blue == orange == size:
                            self.assertIsNone(change)
                            continue
                        self.assertEqual(change.host, host)
                        self.assertEqual(tuple(change.teams.count(t) for t in (0, 1)), (size-blue, size-orange))
                        cfg = lan_match(change.teams, change.host)
                        self.assertEqual([p.team for p in cfg.player_configurations if isinstance(p.variety, flat.Human)],
                                         [host] if host is not None else [])
                        self.assertEqual(cfg.existing_match_behavior, flat.ExistingMatchBehavior.ContinueAndSpawn)
                        self.assertEqual(cfg.launcher, flat.Launcher.NoLaunch)

    def test_hold_space_for_a_guest_then_fill_the_other_side_and_refill_after_leave(self):
        home = ("Home", 0)
        first = config((0, 1, 0, 1, 1), 0)
        self.assertIsNone(self.observe(first, home))
        self.events.extend(["Peer", "Peer"])
        hold = self.observe(first, home, now=101)
        self.assertEqual(hold.teams, (0, 1, 1))
        self.assertTrue(hold.releasing)
        self.fill.sent(hold.teams)
        self.assertIsNone(self.observe(first, home, now=101.2))
        reserved = config(hold.teams, 0)
        self.assertIsNone(self.observe(reserved, home, now=102))
        joined = self.observe(reserved, home, ("Peer", 1), now=104)
        self.assertEqual(joined.teams, (0, 1, 0, 1))
        self.fill.sent(joined.teams)
        both = config(joined.teams, 0)
        self.events.append("Peer")
        self.assertIsNone(self.observe(both, home, ("Peer", 1), now=106))
        moved = self.observe(both, home, ("Peer", 0), now=109)
        self.assertEqual(moved.teams, (0, 1, 1, 1))
        self.assertEqual(moved.host, 0)
        self.assertEqual(self.observe(both, home, now=110).teams, (0, 1, 0, 1, 1))

    def test_missing_configured_car_and_renamed_bots_never_displace_a_player(self):
        full = config((0, 1)*3)
        active = roster(full)
        before = replace(stats(active), players=tuple((f"Car {i}", i % 2) for i in range(6)))
        self.assertIsNone(self.fill.plan(self.log, before, active, full, 100))
        seated = replace(before, players=(("Peer", 0), *before.players[1:]),
                         player_ids=("Peer", *before.player_ids[1:]))
        self.assertIsNone(self.fill.plan(self.log, seated, active, full, 100.1))
        change = self.fill.plan(self.log, seated, active, full, 101)
        self.assertTrue(change.releasing)
        self.assertEqual(change.teams, (0, 1, 0, 1, 1))
        self.assertIsNone(change.host)

    def test_empty_wait_unverified_occupants_and_foreign_bots(self):
        self.assertIsNone(self.observe(config(), stable=29.99))
        self.assertIsNone(self.observe(config(), ("Guest", 0), packet=False))
        self.assertIsNone(self.observe(config(), ("Peer", 1), stable=.99))
        self.assertIsNone(self.observe(config(), ("Home", 1), ("Home", 0)))
        stranger = roster(config((1,)), ("Home", 0))
        self.assertIsNone(self.fill.plan(self.log, stats(stranger), stranger, config(), 100))
        self.log.bots_off = False
        self.assertIsNone(self.observe(config(), ("Home", 1)))

    def test_only_verified_remaining_cars_can_refill_after_host_spectates(self):
        self.lineup.owns.return_value = True
        cfg = config((0, 1, 0, 1), 0)
        peer = ("Peer", 1)
        self.assertIsNone(self.observe(cfg, ("Home", 0), peer))
        self.assertIsNone(self.observe(cfg, peer, now=102, skip=(2,), packet=False))
        after = self.observe(cfg, peer, now=103, packet=False)
        self.assertEqual(after.teams, (0, 1, 0, 1, 0))
        self.assertIsNone(after.host)
        self.assertIsNone(self.observe(cfg, now=104, stable=29.9))
        self.assertEqual(self.observe(cfg, now=135, stable=30).teams, (0, 1)*3)

    def test_multiple_arrivals_and_cancelled_join_reservations(self):
        home = ("Home", 0)
        initial = config((0, 1, 0, 1, 1), 0)
        self.assertIsNone(self.observe(initial, home))
        self.events.extend(["Peer1", "Peer2", "Peer1"])
        self.assertEqual(self.observe(initial, home, now=110).teams, (1,))
        reserved = config((1,), 0)
        self.assertEqual(self.observe(reserved, home, ("Peer1", 1), now=112).teams, (0, 1))
        self.assertEqual(self.observe(reserved, home, ("Peer1", 1), now=141).teams, (0, 1, 0, 1))

    def test_wait_for_confirmation_and_reset_at_a_new_match(self):
        solo = config()
        guest = ("Peer", 1)
        change = self.observe(solo, guest)
        self.fill.sent(change.teams)
        for at in (100.5, 104, 125):
            self.assertIsNone(self.observe(solo, guest, now=at))
        live = roster(solo, guest)
        new = replace(stats(live), guid="another-match")
        self.assertEqual(self.fill.plan(self.log, new, live, solo, 126), change)

    def test_seat_taken_during_preparation_cancels_the_whole_request(self):
        old = roster(config(), ("Home", 1))
        new = roster(config(), ("Home", 1), ("Peer", 0))
        manager = Mock(packet=old)
        self.lineup.prepare.side_effect = lambda teams, *args, **kw: config(teams).player_configurations
        with patch("exhibition.enabled", return_value=True), patch("exhibition.STOP") as stop, \
                patch("exhibition.hosting", return_value=True), patch("exhibition.connected_to_game", return_value=True), \
                patch("exhibition.sleep"), patch("exhibition.StatsObserver") as feeds:
            stop.exists.side_effect = [False, False, True]
            feeds.return_value.start.return_value.current.side_effect = [stats(old), stats(new)]
            watch_room(manager, Mock(), self.log, teams=self.lineup)
        self.lineup.prepare.assert_called_once()
        manager.start_match.assert_not_called()
