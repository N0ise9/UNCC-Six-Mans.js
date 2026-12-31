"""Exercise the pinned RLBot wire format without starting a server or game."""
from math import pi
from unittest import TestCase
from unittest.mock import Mock

from rlbot import flat
from rlbot.managers import MatchManager

from watch_bot import Playback, configure, owns_config, owns_match


SESSION = "f08cbd795f28bf5c"
Phase = flat.MatchPhase


def game(size=2):
    cfg = configure(flat.MatchConfiguration(), size, SESSION)
    for i, player in enumerate(cfg.player_configurations):
        player.player_id = i - 321  # Simulate RLBot's assigned IDs.
    return flat.MatchConfiguration.unpack(cfg.pack())


def packet(cfg, now=0, phase=Phase.Active, **first):
    players = [dict(is_bot=True, team=p.team, player_id=p.player_id, name=p.variety.name)
               for p in reversed(cfg.player_configurations)]
    players[0].update(first)
    return flat.GamePacket(
        match_info=flat.MatchInfo(seconds_elapsed=now, match_phase=phase),
        players=[flat.PlayerInfo(**p) for p in players],
        teams=[flat.TeamInfo(0), flat.TeamInfo(1)], balls=[flat.BallInfo()])


def trace(duration=2):
    def body(i, end):
        return dict(p=[200 * end, i, 100], r=[0, -3.1 if end else 3.1, 0],
                    v=[100, -200, 500], w=[1, 2, 3], boost=80 - end * 20)

    return dict(size=2, frames=[
        dict(t=end * duration, ball=body(10, end), cars=[body(i, end) for i in range(4)])
        for end in (0, 1)])


class WatchTests(TestCase):
    def setUp(self):
        self.cfg = game()
        self.manager = MatchManager()
        self.sent = self.manager.rlbot_interface.send_bytes = Mock()
        self.playback = Playback(2, SESSION)
        self.playback.play(trace())

    def step(self, now, phase=Phase.Active):
        return self.playback.step(self.manager, self.cfg, packet(self.cfg, now, phase))

    def state(self):
        return flat.InterfacePacket.unpack(self.sent.call_args.args[0]).message

    def test_local_exhibitions_have_no_user_or_auto_started_agents(self):
        for size in (1, 2, 3):
            cfg = game(size)
            self.assertTrue(owns_match(cfg, packet(cfg), size, SESSION))
            self.assertFalse(owns_match(cfg, packet(cfg), size, "a" * 16))
            self.assertTrue(cfg.skip_replays and cfg.instant_start and cfg.enable_state_setting)
            self.assertFalse(cfg.wait_for_agents or cfg.auto_start_agents or cfg.auto_save_replay)
            self.assertEqual(cfg.launcher, flat.Launcher.NoLaunch)
            self.assertEqual(cfg.existing_match_behavior, flat.ExistingMatchBehavior.Restart)
            self.assertEqual(cfg.mutators.match_length, flat.MatchLengthMutator.Unlimited)
            for p in cfg.player_configurations:
                self.assertIsInstance(p.variety, flat.CustomBot)
                self.assertFalse(p.variety.run_command)
        for size, session in ((True, SESSION), (4, SESSION), (2, "")):
            with self.assertRaises(ValueError):
                configure(flat.MatchConfiguration(), size, session)

    def test_neither_config_nor_live_roster_is_sufficient_on_its_own(self):
        self.assertFalse(owns_config(None, 2, SESSION))
        self.assertFalse(owns_match(self.cfg, None, 2, SESSION))
        for key, value in (("enable_state_setting", False), ("freeplay", True),
                           ("existing_match_behavior", flat.ExistingMatchBehavior.ContinueAndSpawn)):
            cfg = game()
            setattr(cfg, key, value)
            self.assertFalse(owns_config(cfg, 2, SESSION))
        for key, value in (("player_id", -321), ("team", 0), ("name", "Other"), ("is_bot", False)):
            live = packet(self.cfg, **{key: value})
            self.assertFalse(owns_match(self.cfg, live, 2, SESSION))
        self.cfg.player_configurations[0].variety.agent_id = "norm/practice"
        self.assertFalse(owns_config(self.cfg, 2, SESSION))

    def test_live_spectator_only_and_loss_is_permanent(self):
        self.assertEqual(self.playback.step(self.manager, None, None), "waiting")
        self.assertEqual(self.step(0, Phase.Countdown), "waiting")
        self.sent.assert_not_called()
        self.assertEqual(self.step(1, Phase.Kickoff), "playing")
        live = packet(self.cfg, 2, is_bot=False)
        self.assertEqual(self.playback.step(self.manager, self.cfg, live), "lost")
        self.playback.play(trace())
        self.assertEqual(self.step(3), "lost")
        self.sent.assert_called_once()

    def test_full_physics_interpolation_and_packet_index_mapping(self):
        self.step(0)
        self.assertEqual(self.state().ball_states[0].physics.velocity.x, 0)
        self.step(1.55)
        self.step(1.55)
        self.assertEqual(self.sent.call_count, 2)
        state = self.state()
        self.assertEqual([c.physics.location.y for c in state.car_states], [3, 2, 1, 0])
        self.assertAlmostEqual(state.car_states[-1].boost_amount, 70, places=4)
        ball = state.ball_states[0].physics
        self.assertAlmostEqual(ball.location.x, 100, places=4)
        self.assertAlmostEqual(ball.rotation.yaw, pi, places=5)
        self.assertEqual((ball.velocity.z, ball.angular_velocity.y), (500, 2))
        self.assertEqual(self.step(3.1), "finished")
        self.assertEqual(self.state().car_states[-1].physics.location.x, 200)
        self.assertEqual(self.state().car_states[-1].physics.velocity.z, 0)

    def test_short_attempt_slows_down_and_excludes_pause_time(self):
        self.playback.play(trace(.3))
        self.step(0)
        self.step(1.3)
        self.assertAlmostEqual(self.state().ball_states[0].physics.velocity.x, 20)
        self.assertEqual(self.step(10, Phase.Paused), "waiting")
        self.assertEqual(self.step(15), "playing")
        self.assertAlmostEqual(self.state().ball_states[0].physics.location.x, 100, places=4)
        self.assertEqual(self.step(16.3), "finished")

    def test_aerial_orientation_and_respawn_do_not_flip_or_slide_across_the_field(self):
        attempt = trace()
        a, b = attempt["frames"]
        a["cars"][0]["r"] = [1.55, 0, 0]
        b["cars"][0]["r"] = [1.55, pi, pi]
        a["cars"][1]["demolished"] = True
        b["cars"][1]["demolished"] = False
        b["cars"][1]["p"] = [-3000, 4000, 17]
        self.playback.play(attempt)
        self.step(0)
        self.step(1.55)
        cars = self.state().car_states
        self.assertAlmostEqual(cars[-1].physics.rotation.pitch, pi / 2, places=5)
        self.assertAlmostEqual(cars[-1].physics.rotation.yaw, 0)
        self.assertEqual(cars[-2].physics.location.x, 0)
        self.step(2.6)
        self.assertEqual(self.state().car_states[-2].physics.location.x, -3000)

    def test_goal_and_countdown_do_not_consume_the_next_attempt(self):
        self.assertEqual(self.step(0), "playing")
        self.assertEqual(self.step(1, Phase.GoalScored), "finished")
        self.playback.play(trace())
        self.assertEqual(self.step(2, Phase.Replay), "waiting")
        self.assertEqual(self.step(6, Phase.Countdown), "waiting")
        self.sent.assert_called_once()
        self.assertEqual(self.step(8, Phase.Kickoff), "playing")
        self.assertEqual(self.state().ball_states[0].physics.location.x, 0)
        self.assertEqual(self.step(1), "lost")
        self.assertEqual(self.sent.call_count, 2)

    def test_invalid_or_missing_attempt_never_sets_state(self):
        self.playback.play(None)
        for bad in (trace(0), trace(float("nan")), dict(size=1, frames=trace()["frames"])):
            with self.assertRaises(ValueError):
                self.playback.play(bad)
        bad = trace()
        bad["frames"][-1]["cars"][0]["p"][2] = float("inf")
        with self.assertRaises(ValueError):
            self.playback.play(bad)
        self.assertEqual(self.step(1), "waiting")
        self.sent.assert_not_called()
