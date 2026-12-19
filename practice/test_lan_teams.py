"""Spectator lineups run through the installed RLBot serializers without launching agents."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from rlbot import flat

from bot import exhibition_roster
from exhibition import Change, SelfPlay, lan_match
from lan_lineup import LineupError, catalog, dashboard, selection
from lan_teams import Teams, seats, signature
from test_selfplay import frame, roster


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
