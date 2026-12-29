"""Spectator lineups run through the installed RLBot serializers without launching agents."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from rlbot import flat

from bot import exhibition_roster
from exhibition import Change, SelfPlay, lan_match
from lan_lineup import LineupError, catalog, dashboard, selection
from lan_teams import Teams, ready, seats, signature
from test_selfplay import frame, roster


class PhaseTwoTeamsTests(TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.home / "match"
        for folder in (self.folder, self.home / "academy"):
            folder.mkdir()
            (folder / "enabled").touch()
        self.available = self.enterContext(patch("lan_teams.available", return_value=123))
        self.enterContext(patch("lan_lineup.match_available", self.available))
        self.enterContext(patch("lan_teams.legacy_ready", side_effect=AssertionError))
        (self.home / "lan-teams.json").write_text('{"blue":"norm-99","orange":"norm-22"}')
        self.pack = self.home / "fixtures"
        for name, tags in (("Example", '"teamplay","1v1"'), ("Duel", '"1v1"'), ("Trio", '"3v3"')):
            bot = self.pack / name
            bot.mkdir(parents=True)
            (bot / "runner.exe").touch()
            (bot / "bot.toml").write_text(
                f'[settings]\nname="{name}"\nagent_id="test/{name}"\nrun_command="runner.exe"\n'
                f'[details]\ntags=[{tags}]\n')
        bots = catalog(self.home, self.pack)
        self.codes = {b.name: code for code, b in bots.items()}
        self.enterContext(patch("lan_teams.catalog", return_value=bots))
        self.teams = Teams(self.home)

    def request(self, *values):
        def no_archive(_):
            self.fail("Phase 2 must not read or pin legacy models")
        return dashboard(values or None, home=self.home, pack=self.pack, archive=no_archive, host=True)

    def test_settings_and_legacy_pins_stay_separate_and_sizes_are_enforced(self):
        initial = self.request()
        self.assertEqual((initial["blue"], initial["orange"]), ("norm", "norm"))
        self.assertTrue(initial["normAvailable"])
        self.assertEqual(initial["generations"], [])
        duel, trio = self.codes["Duel"], self.codes["Trio"]
        self.request("norm", duel)
        for choices in (("norm-99", "norm"), (duel, trio), ("norm", "b-0000000000000000")):
            with self.assertRaises(LineupError):
                self.request(*choices)
        self.assertEqual(selection(self.home), ("norm", duel))
        self.assertEqual(json.loads((self.home / "lan-teams.json").read_bytes())["blue"], "norm-99")
        self.assertIsNone(self.teams.prepare((0, 1) * 2, 100))
        self.assertIn("2v2", self.request()["warning"])
        self.assertIsNotNone(self.teams.prepare((1, 0), 103))
        self.request(duel, "norm")
        self.assertFalse(self.teams.unchanged())
        (self.folder / "lan-teams.json").write_text('{"blue":"norm-99","orange":"norm"}')
        self.assertIsNone(self.teams.prepare((0, 1), 106))
        self.assertIn("warning", self.request())

    def dispatch(self, pairing, size=3):
        self.request(*pairing)
        teams = Teams(self.home)
        sides = (1, 0) * size
        players = teams.prepare(sides, 100)
        self.assertIsNotNone(players)
        self.assertTrue(teams.unchanged())
        cfg = lan_match(sides, players=players)
        teams.sent(cfg, True)
        cfg = flat.MatchConfiguration.unpack(cfg.pack())
        for i, p in enumerate(cfg.player_configurations):
            p.player_id = i + 1
        packet = flat.GamePacket(
            players=[flat.PlayerInfo(player_id=p.player_id, team=p.team, name=p.variety.name, is_bot=True)
                     for p in cfg.player_configurations],
            match_info=flat.MatchInfo(match_phase=flat.MatchPhase.Active))
        return teams, cfg, packet

    def test_champion_follows_promotions_and_reports_the_driver_actually_playing(self):
        lineup = ("norm", self.codes["Example"])
        with patch("league_live.available", return_value=(123, 0)) as champion:
            saved = dashboard(lineup, home=self.home, pack=self.pack, control_mode="champion")
            self.assertEqual((saved["controlMode"], saved["championUpdate"]), ("champion", 0))
            teams, cfg, packet = self.dispatch(lineup)
            teams.observe(cfg, packet, True, 101)
            (self.folder / "playing.json").write_text(json.dumps(dict(
                version=1, pid=os.getpid(), updatedAt=datetime.now(timezone.utc).isoformat(),
                generation=123, controlMode="champion", autonomous=True,
                controlUpdates=0, foundationGeneration=123)))
            champion.return_value = (123, 150)
            state = self.request()
            self.assertEqual(state["active"]["blue"], "Norm · Champion 0")
            self.assertEqual((state["controlMode"], state["championUpdate"]), ("champion", 150))
            champion.return_value = None
            with self.assertRaisesRegex(LineupError, "unavailable"):
                dashboard(lineup[::-1], home=self.home, pack=self.pack, control_mode="champion")
            self.assertEqual(selection(self.home), lineup)

    def report_driver(self):
        (self.folder / "playing.json").write_text(json.dumps(
            dict(version=1, pid=os.getpid(), updatedAt=datetime.now(timezone.utc).isoformat(), generation=77)))

    def test_external_bots_can_fill_either_or_both_sides_without_norm(self):
        self.available.return_value = None
        pack, stock = self.codes["Example"], self.codes["All-Star (built-in)"]
        for pairing in ((pack, stock), (stock, pack), (pack, pack), (stock, stock)):
            teams, cfg, packet = self.dispatch(pairing)
            self.report_driver()  # Even a recent unrelated driver must be ignored.
            teams.heartbeat("playing")
            self.assertEqual(json.loads((self.folder / "play-status.json").read_bytes())["phase"], "connected")
            self.assertIsNone(self.request()["active"])
            teams.observe(cfg, packet, True, 101)
            teams.heartbeat("playing")
            status = json.loads((self.folder / "play-status.json").read_bytes())
            self.assertEqual((status["phase"], status["generation"]), ("playing", 0))
            state = self.request()
            self.assertFalse(state["normAvailable"])
            labels = [self.codes[state["active"][side]] for side in ("blue", "orange")]
            self.assertEqual(tuple(labels), pairing)
            self.assertEqual(state["active"]["size"], 3)
            for p in cfg.player_configurations:
                self.assertEqual(isinstance(p.variety, flat.PsyonixBot), pairing[p.team] == stock)
            teams.observe(cfg, None, False, 102)
            self.assertIsNone(self.request()["active"])

    def test_mixed_lineups_report_pinned_generation_and_relinquish_seats_to_people(self):
        pack = self.codes["Example"]
        for pairing in ((pack, "norm"), ("norm", pack)):
            teams, cfg, packet = self.dispatch(pairing)
            log = SimpleNamespace(guest_joins=0, host_name="Local", team_size=3, arena="arena_p", bots_off=True)
            plan = SelfPlay(log, teams)
            self.assertIsNone(plan.plan(log, frame([(p.name, p.team) for p in packet.players]), packet, cfg, 101))
            self.assertTrue(plan.active)
            teams.observe(cfg, packet, True, 101)
            self.report_driver()
            teams.heartbeat("playing")
            active = self.request()["active"]
            self.assertEqual([active[side] for side in ("blue", "orange")],
                             ["Norm · Gen 77" if side == "norm" else "Example" for side in pairing])
            self.assertTrue(Teams(self.home).owns(cfg))
            self.request(pack, pack)
            self.assertEqual(self.request()["active"], active)
            with patch("exhibition.HOME", self.home):
                joined = roster(cfg, ("Local", 0), skip=(1,))
                current = frame([(p.name, p.team) for p in joined.players])
                change = plan.plan(log, current, joined, cfg, 102)
            self.assertEqual(change, Change((1,), 0))
            norm, host = lan_match(change.teams, change.host).player_configurations
            self.assertEqual(norm.variety.agent_id, "norm/practice")
            self.assertIsInstance(host.variety, flat.Human)
            teams.observe(cfg, joined, True, 102)
            self.assertIsNone(self.request()["active"])

    def test_open_seats_can_be_uneven_but_must_have_two_supported_teams(self):
        for blue in range(5):
            for orange in range(5):
                sides = (0,) * blue + (1,) * orange
                self.assertEqual(ready(self.home, sides), 1 <= blue <= 3 and 1 <= orange <= 3)
        self.assertFalse(ready(self.home, (0, 1, 2)))
        self.available.return_value = None
        self.assertFalse(ready(self.home, (0, 1)))
        self.assertIsNone(self.teams.prepare((0, 1), 100))

    def test_spectator_seats_bypass_old_selection_and_leave_legacy_status_alone(self):
        sides = (0, 1) * 3
        players = self.teams.prepare(sides, 100)
        self.assertEqual([p.team for p in players], list(sides))
        self.assertEqual({p.variety.agent_id for p in players}, {"norm/practice"})
        self.assertTrue(self.teams.unchanged())
        cfg = lan_match(sides, players=players)
        self.teams.sent(cfg, True)
        self.teams.observe(cfg, roster(cfg), True, 105)
        self.assertTrue(self.teams.owns(cfg))
        self.assertFalse((self.home / "lan-active.json").exists())
        self.available.return_value = None
        self.assertFalse(self.teams.unchanged())

    def test_phase_two_guest_can_take_a_seat_even_if_the_model_is_unavailable(self):
        log = SimpleNamespace(guest_joins=0, host_name="Local", team_size=3, arena="arena_p", bots_off=True)
        sides = (0, 1) * 3
        cfg = lan_match(sides, players=self.teams.prepare(sides, 100))
        for index, car in enumerate(cfg.player_configurations):
            car.player_id = index + 1
        plan = SelfPlay(log, self.teams)
        self.assertEqual(plan.plan(log, frame(), None, None, 100), Change(sides, None))
        self.teams.sent(cfg, True)
        plan.sent(Change(sides, None))
        packet = roster(cfg)
        current = frame([(p.name, p.team) for p in packet.players])
        self.assertIsNone(plan.plan(log, current, packet, cfg, 101))
        self.assertTrue(plan.active)
        self.available.return_value = None
        with patch("exhibition.HOME", self.home):
            joined = roster(cfg, ("Local", 0), skip=(0,))
            current = frame([(p.name, p.team) for p in joined.players])
            self.assertEqual(plan.plan(log, current, joined, cfg, 102), Change((), 0))

    def test_only_fresh_live_driver_status_supersedes_the_current_snapshot(self):
        now = datetime.now(timezone.utc)
        driver = dict(version=1, pid=os.getpid(), updatedAt=now.isoformat(), generation=77)
        status = self.folder / "play-status.json"
        for changes in ({}, dict(version=2), dict(pid=0), dict(updatedAt="bad"),
                        dict(generation=True), dict(updatedAt=(now-timedelta(seconds=11)).isoformat()),
                        dict(updatedAt=(now+timedelta(seconds=20)).isoformat())):
            (self.folder / "playing.json").write_text(json.dumps({**driver, **changes}))
            self.teams.heartbeat("connected")
            connected = json.loads(status.read_bytes())
            self.assertEqual((connected["phase"], connected["generation"]), ("connected", 123))
            self.teams.heartbeat("playing")
            live = json.loads(status.read_bytes())
            self.assertEqual((live["phase"], live["generation"]),
                             ("connected", 123) if changes else ("playing", 77))
            self.assertEqual((live["pid"], live["version"]), (os.getpid(), 1))
            self.assertGreaterEqual(datetime.fromisoformat(live["updatedAt"]), now)


class TeamsTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.pack = self.home / "LAN Bots"
        self.bot = self.pack / "Example"
        self.bot.mkdir(parents=True)
        (self.bot / "runner.exe").touch()
        self.text = ('[settings]\nname="Example"\nagent_id="example/demo"\nrun_command="runner.exe"\n'
                     '[settings.environment]\nVARIANT="normal"\n[details]\ntags=["1v1","teamplay"]\n')
        (self.bot / "bot.toml").write_text(self.text)
        self.catalog = catalog(self.home, self.home / "empty")
        self.code = next(k for k, b in self.catalog.items() if b.name == "Example")
        self.enterContext(patch("lan_teams.catalog", return_value=self.catalog))
        self.enterContext(patch("lan_teams.ready", return_value=True))
        self.teams = Teams(self.home)

    def request(self, *values):
        return dashboard(values or None, home=self.home, pack=self.home / "empty",
                         archive=lambda _: [dict(generation=22, sizes=[2], sources=["Approved 2v2"])])

    def test_choices_are_checked_and_unavailable_rosters_leave_slots_open(self):
        self.assertEqual(selection(self.home), ("norm", "norm"))
        self.request("norm-22", self.code)
        for choice in ("norm-23", "norm-0", "b-0000000000000000", "../file", "norm-1.2"):
            with self.assertRaises(LineupError):
                self.request(choice, self.code)
        self.assertEqual(selection(self.home), ("norm-22", self.code))
        self.assertIsNone(self.teams.prepare((0, 1) * 3, 100))
        self.assertIn("3v3", self.teams.warning)
        self.request("norm", "norm")
        self.assertFalse(self.teams.unchanged())
        self.assertEqual(len(self.teams.prepare((0, 1) * 3, 104)), 6)

    def test_only_local_native_bot_configs_are_discovered(self):
        for entry in ("../outside.exe", "runner.exe & run", "cmd /c runner.exe", "none.exe"):
            (self.pack / "outside.exe").touch()
            (self.bot / "bot.toml").write_text(self.text.replace("runner.exe", entry))
            self.assertNotIn("Example", [b.name for b in catalog(self.home, self.home / "empty").values()])

    def test_hivemind_seats_keep_original_name_and_accept_server_suffixes(self):
        (self.bot / "bot.toml").write_text(self.text.replace("[settings]", "[settings]\nhivemind=true"))
        bots = catalog(self.home, self.home / "empty")
        choice = next(key for key, b in bots.items() if b.name == "Example")
        sides = (0, 1) * 3
        cfg = lan_match(sides, players=seats(sides, (choice, choice), bots))
        before = signature(cfg)
        for i, p in enumerate(cfg.player_configurations):
            self.assertEqual(p.variety.name, "Example")
            if i:
                p.variety.name += f" ({i + 1})"
        self.assertEqual(signature(cfg), before)

    def test_team_choice_is_independent_of_slot_order_and_preserves_launch_environment(self):
        for size in (1, 2, 3):
            for side in (0, 1):
                teams = (1, 0) * size
                choices = ["norm", "norm"]
                choices[side] = self.code
                self.request(*choices)
                lineup = Teams(self.home)
                cfg = lan_match(teams, players=lineup.prepare(teams, 100))
                self.assertEqual(cfg.existing_match_behavior, flat.ExistingMatchBehavior.ContinueAndSpawn)
                self.assertEqual(cfg.launcher, flat.Launcher.NoLaunch)
                lineup.sent(cfg, True)
                cfg = flat.MatchConfiguration.unpack(cfg.pack())
                for i, car in enumerate(cfg.player_configurations):
                    car.player_id = i + 1
                ours = [p.variety for p in cfg.player_configurations if p.team != side]
                self.assertEqual(sum(bool(p.run_command) for p in ours), 1)
                self.assertEqual({x.name: x.value for x in ours[0].environment}["NORM_CARS"], str(size))
                for p in cfg.player_configurations:
                    if p.team == side:
                        self.assertEqual(p.variety.run_command, "runner.exe")
                        self.assertEqual(p.variety.environment[0].value, "normal")
                packet = roster(cfg)
                verified, pins = exhibition_roster(cfg, packet.players)
                self.assertEqual(len(verified), size)
                self.assertFalse(pins)
                lineup.observe(cfg, packet, True, 104)
                self.assertTrue(lineup.owns(cfg))
                self.assertEqual(lineup.active["size"], size)
                cfg.player_configurations[0].player_id += 99
                self.assertFalse(lineup.owns(cfg))

    def test_only_a_dispatched_pack_roster_can_yield_to_a_guest(self):
        log = SimpleNamespace(guest_joins=0, host_name="Local", team_size=3, arena="arena_p", bots_off=True)
        self.request("norm", self.code)
        teams = (0, 1) * 3
        cfg = lan_match(teams, players=self.teams.prepare(teams, 100))
        for i, car in enumerate(cfg.player_configurations):
            car.player_id = i + 1
        plan = SelfPlay(log, self.teams)
        self.assertIsNone(plan.plan(log, frame(), None, cfg, 100))
        self.teams.sent(cfg, True)
        plan.sent(Change(teams, None))
        packet = roster(cfg)
        current = frame([(p.name, p.team) for p in packet.players])
        self.assertIsNone(plan.plan(log, current, packet, cfg, 101))
        self.assertTrue(plan.active)
        log.guest_joins += 1
        self.assertEqual(plan.plan(log, current, roster(cfg), cfg, 102), Change((), None))
