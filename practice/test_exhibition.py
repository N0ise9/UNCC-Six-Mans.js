from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rlbot import flat

import exhibition


def packet(tick, *, bot=False, phase=flat.MatchPhase.Active):
    return flat.GamePacket(
        match_info=flat.MatchInfo(frame_num=tick, match_phase=phase),
        players=[flat.PlayerInfo(is_bot=bot, team=0, name="Norm" if bot else "Player")],
        teams=[flat.TeamInfo(0), flat.TeamInfo(1)],
        balls=[flat.BallInfo()],
    )


class LauncherTests(TestCase):
    def test_existing_session_is_never_launched_over(self):
        for name in ("RocketLeague.exe", "RLBotServer.exe"):
            with patch("exhibition.psutil.process_iter", return_value=[SimpleNamespace(info={"name": name})]), \
                    patch("exhibition.MatchManager") as manager, self.assertRaises(RuntimeError):
                exhibition.launch(host=True, epic=False)
            manager.assert_not_called()

    def test_host_warm_up_does_not_load_norm(self):
        config = exhibition.match(epic=True, warmup=True)
        self.assertEqual(config.launcher, flat.Launcher.Epic)
        self.assertTrue(all(isinstance(p.variety, flat.PsyonixBot) for p in config.player_configurations))

    def test_only_add_norm_on_blue_after_explicit_host_signal_and_new_packets(self):
        manager = Mock(packet=packet(1))
        with patch("builtins.input", return_value=""), \
                patch("exhibition.sleep", side_effect=lambda _: setattr(manager, "packet", packet(4))), \
                patch("builtins.print"):
            self.assertTrue(exhibition.add_blue(manager))
        manager.start_match.assert_called_once()
        args, kwargs = manager.start_match.call_args
        game = flat.MatchConfiguration.unpack(args[0].pack())
        self.assertEqual(game.existing_match_behavior, flat.ExistingMatchBehavior.ContinueAndSpawn)
        self.assertEqual(game.launcher, flat.Launcher.NoLaunch)
        self.assertFalse(kwargs["ensure_server_started"])
        car, = game.player_configurations
        self.assertEqual((car.team, car.variety.agent_id), (0, "norm/practice"))
        self.assertTrue(exhibition.has_norm(packet(5, bot=True)))
        self.assertFalse(exhibition.has_norm(packet(5)))

    def test_never_spawn_into_a_stale_or_inactive_game_or_replace_a_bot(self):
        for before, after in [(packet(1), packet(1)), (packet(1), None),
                              (packet(1), packet(2, bot=True)), (packet(1), packet(2, phase=flat.MatchPhase.Ended))]:
            manager = Mock(packet=before)
            with patch("builtins.input", side_effect=["", "q"]), patch("builtins.print"), \
                    patch("exhibition.sleep", side_effect=lambda _: setattr(manager, "packet", after)):
                self.assertFalse(exhibition.add_blue(manager))
            manager.start_match.assert_not_called()
