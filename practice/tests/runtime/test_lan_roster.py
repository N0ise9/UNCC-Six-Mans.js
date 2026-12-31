from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from lan import LanLog


class RoomRosterTests(TestCase):
    PARTY = ("[0007.41] Party: HandleLocalPlayerLoginStatusChanged PlayerName=Home Team "
             "PlayerID=Local|1 LoginStatus=LS_LoggedIn IsPrimary=True IsInParty=False")
    MAP = ("Log: LoadMap: Arena_P?Game=TAGame.GameInfo_Soccar_TA?Lan?Listen"
           "?GameTags=BotsNone,PlayerCount4")
    LAN = "ScriptLog: MatchTypeClass=(MatchType_Lan_TA)"
    LOCAL = ("[0010.52] ListenServer: ListenServer_TA_0 AllowPlayerLogin PlayerID=Local|1 "
             "Options=?Game=TAGame.GameInfo_Soccar_TA?GameTags=BotsNone,PlayerCount4?Name=Home%20Team")
    GUEST = ("[0011.12] ListenServer: ListenServer_TA_0 AllowPlayerLogin PlayerID=Guest|2 "
             "Options=?Name=Visitor?NumPlayers=1?Game=TAGame.GameInfo_Soccar_TA?GameTags=PlayerCount8")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "Launch.log"
        self.log = LanLog(self.path)

    def append(self, *lines):
        with self.path.open("a", encoding="utf-8") as file:
            for line in lines:
                file.write(line + "\n")
        return self.log.current()

    def test_occupancy_source_and_guest_activity_follow_game_and_room_lifetimes(self):
        start = "[0007.40] StatsAPI: PacketSendRate=(120.0000) Port=(49125) WebPort=(49126)"
        self.append(start, self.PARTY, self.MAP, self.LAN, self.LOCAL)
        self.assertEqual((self.log.webport, self.log.arena, self.log.guest_joins), (49126, "arena_p", 0))
        self.append(self.GUEST)
        self.assertEqual(self.log.guest_joins, 1)
        self.append(self.MAP, self.LAN)
        self.assertEqual((self.log.webport, self.log.guest_joins), (49126, 0))
        self.path.write_text(self.MAP + "\n")
        self.log.current()
        self.assertIsNone(self.log.webport)

    def test_guests_require_unique_exact_remote_ids_from_this_room(self):
        host = "Steam|76561198000000003|0"
        first = "Steam|76561198000000001|0"
        second = "Steam|76561198000000002|0"
        local = self.LOCAL.replace("Local|1", host)
        guest = self.GUEST.replace("Guest|2", first)
        self.append(self.PARTY.replace("Local|1", host), self.MAP, self.LAN, local)
        self.assertFalse(self.log.verified_guests((first,)))
        # Rocket League can log the same login twice for a single connection.
        self.append(guest, guest)
        self.assertTrue(self.log.verified_guests((first,)))
        for ids in ((), ("",), (first, ""), (first, first), (first, second), (host,), (first, host),
                    (first[:-1] + "1",), ("76561198000000001",)):
            with self.subTest(ids=ids):
                self.assertFalse(self.log.verified_guests(ids))
        self.append(self.GUEST.replace("Guest|2", second).replace("Visitor", "Visitor2"))
        self.assertTrue(self.log.verified_guests((second, first)))
        self.append(self.MAP, self.LAN, local)
        self.assertFalse(self.log.verified_guests((first,)))
        self.assertFalse(self.log.verified_guests((second,)))
        self.append(guest)
        self.assertTrue(self.log.verified_guests((first,)))
        self.assertFalse(self.log.verified_guests((first, second)))

    def test_live_platform_accounts_distinguish_a_guest_before_login_log_flush(self):
        host = "Steam|76561198000000003|0"
        remote = "Steam|76561198000000001|0"
        self.append(self.PARTY.replace("Local|1", host), self.MAP, self.LAN, self.LOCAL.replace("Local|1", host))
        self.assertTrue(self.log.seated_guests((remote,)))
        self.assertTrue(self.log.seated_guests((remote, "Epic|"+"b"*32+"|0")))
        for ids in ((), (host,), (remote, host), (remote, remote), ("",), ("Guest|1",), ("Steam|0|0",),
                    ("Unknown|0|0",), ("Epic|0|0",), (remote[:-1]+"1",)):
            self.assertFalse(self.log.seated_guests(ids))
        self.append("DevNet: Browse: MENU_Main_p")
        self.assertFalse(self.log.seated_guests((remote,)))

    def test_delayed_duplicate_login_does_not_mask_another_arriving_guest(self):
        self.append(self.PARTY, self.MAP, self.LAN, self.LOCAL, self.GUEST)
        prior = self.log.guest_joins
        self.append(self.GUEST)
        self.assertTrue(self.log.arrivals_seated(prior, ("", "Guest|2")))
        self.assertFalse(self.log.arrivals_seated(prior, ("", "")))
        self.assertFalse(self.log.arrivals_seated(prior, ("Guest|2", "Guest|2")))
        self.append(self.GUEST.replace("Guest|2", "Guest|3"), self.GUEST)
        self.assertFalse(self.log.arrivals_seated(prior, ("", "Guest|2")))
        self.assertTrue(self.log.arrivals_seated(prior, ("Guest|3", "Guest|2")))
        self.append(self.GUEST.replace("Guest|2", "Unknown"))
        self.assertFalse(self.log.arrivals_seated(prior, ("Guest|3", "Guest|2", "")))

    def test_buffered_guest_login_requires_a_complete_id_and_counts_once(self):
        self.append(self.PARTY, self.MAP, self.LAN, self.LOCAL)
        prefix, rest = self.GUEST.split(" Options=")
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(prefix)
        self.log.current()
        self.assertFalse(self.log.verified_guests(("Guest|2",)))
        self.assertEqual(self.log.arrivals(0), (0, []))
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(" Options="+rest[:8])
        for _ in range(2):
            self.log.current()
            self.assertEqual(self.log.guest_joins, 0)
            self.assertEqual(self.log.arrivals(0), (1, ["Guest|2"]))
            self.assertEqual(self.log.arrivals(1), (1, []))
            self.assertTrue(self.log.verified_guests(("Guest|2",)))
            self.assertFalse(self.log.verified_guests(("Guest|3",)))
        self.append(rest[8:])
        self.assertTrue(self.log.verified_guests(("Guest|2",)))
        self.assertEqual(self.log.guest_joins, 1)
        self.assertEqual(self.log.arrivals(1), (1, []))
        self.assertTrue(self.log.arrivals_seated(0, ("Guest|2", "")))
        self.append(self.MAP, self.LAN, self.LOCAL)
        self.assertFalse(self.log.verified_guests(("Guest|2",)))

    def test_only_the_current_offline_controller_session_can_spawn(self):
        game = Mock()
        game.create_time.return_value = 0
        args = "[0000.02] Init: Command line: -rlbot RLBot_ControllerURL=127.0.0.1:23233 RLBot_PacketSendRate=240"
        mode = "[0007.40] EAC: bAntiCheatEnabled=(False)"
        self.append(args)
        self.assertFalse(self.log.practice_mode(game, 23233))
        self.append(mode.replace("False", "True"))
        self.assertFalse(self.log.practice_mode(game, 23233))
        self.append(mode)
        self.assertTrue(self.log.practice_mode(game, 23233))
        self.assertFalse(self.log.practice_mode(game, 23231))
        game.create_time.return_value = self.path.stat().st_mtime + 15
        self.assertFalse(self.log.practice_mode(game, 23233))
        game.create_time.return_value = 0
        self.path.write_text(mode + "\n")
        self.log.current()
        self.assertFalse(self.log.practice_mode(game, 23233))
        self.append(args.replace("-rlbot ", ""))
        self.assertFalse(self.log.practice_mode(game, 23233))

    def test_only_the_primary_players_room_login_identifies_the_host(self):
        self.assertIsNone(self.append(self.PARTY, self.MAP))
        self.assertIsNone(self.log.team_size)
        self.assertTrue(self.append(self.LAN, self.GUEST))
        self.assertEqual(self.log.team_size, 2)
        self.assertIsNone(self.log.host_name)
        self.append(self.LOCAL.replace("Local|1", "Guest|2").replace("Home%20Team", "Visitor"))
        self.assertIsNone(self.log.host_name)
        self.append(self.LOCAL, self.GUEST)
        self.assertEqual(self.log.host_name, "Home Team")
        self.assertEqual(self.log.team_size, 2)
        self.append(self.PARTY.replace("LS_LoggedIn", "LS_NotLoggedIn"))
        self.assertIsNone(self.log.host_name)

    def test_new_map_requires_its_own_local_login_and_a_fresh_capacity(self):
        self.append(self.PARTY, self.MAP, self.LAN, self.LOCAL)
        self.append(self.MAP.replace("Count4", "Count6"), self.LAN)
        self.assertEqual(self.log.team_size, 3)
        self.assertIsNone(self.log.host_name)
        self.append(self.LOCAL.replace("Count4", "Count6"))
        self.assertEqual(self.log.host_name, "Home Team")
        self.append("DevNet: Browse: MENU_Main_p")
        self.assertIsNone(self.log.host_name)
        self.assertIsNone(self.log.team_size)
        self.path.write_text(self.MAP + "\n" + self.LAN + "\n" + self.LOCAL + "\n", encoding="utf-8")
        self.log.current()
        self.assertIsNone(self.log.host_name)

    def test_reject_ambiguous_or_unsupported_team_capacity(self):
        for tag in ("", "PlayerCount0", "PlayerCount3", "PlayerCount10", "PlayerCount4,PlayerCount6",
                    "PlayerCount4?GameTags=PlayerCount4", "PlayerCount4extra"):
            with self.subTest(tag=tag):
                self.append(self.MAP.replace("PlayerCount4", tag), self.LAN, self.GUEST)
                self.assertIsNone(self.log.team_size)
        for size in range(1, 5):
            self.append(self.MAP.replace("Count4", "Count" + str(size * 2)), self.LAN)
            self.assertEqual(self.log.team_size, size)

    def test_ambiguous_names_or_unverified_identity_never_select_a_team(self):
        self.append(self.PARTY.replace("IsPrimary=True", "IsPrimary=False"), self.MAP, self.LAN, self.LOCAL)
        self.assertIsNone(self.log.host_name)
        self.append(self.PARTY, self.LOCAL.replace("Home%20Team", "Visitor"))
        self.assertIsNone(self.log.host_name)
        self.append(self.LOCAL.replace("Home%20Team", "%FF"))
        self.assertIsNone(self.log.host_name)
        self.append(self.LOCAL.replace("Home%20Team", "HOME%20TEAM"))
        self.assertEqual(self.log.host_name, "Home Team")
        self.append(self.GUEST.replace("Visitor", "home%20team"))
        self.assertIsNone(self.log.host_name)
        self.append(self.LOCAL)
        self.assertIsNone(self.log.host_name)
        self.append(self.MAP, self.LAN, self.LOCAL)
        self.assertEqual(self.log.host_name, "Home Team")
