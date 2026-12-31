"""Exercise the v5 packet boundary without starting a server or the game."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from rlbot import config, flat

from arena import Controls
from bot import AGENT_ID, NormBot, Phase, output
from driver import LiveLearning
from policy import Model
from neural_features import VERSION
from neural_live import SHAPES


def tensors(generation=1, throttle=2):
    weights = {k: np.zeros(shape, dtype=np.float32) for k, shape in SHAPES.items() if shape}
    weights["trunk.1.weight"].fill(1)
    weights["prior"][5:, 2] = -1e9
    for i, channel in enumerate((throttle, 1, 1, 1, 1, 1, 0, 1)):
        weights["actor.bias"][3 * i + channel] = 1
    return dict(weights, version=np.int64(VERSION), generation=np.int64(generation))


def packet(time, phase=Phase.Active, scores=(0, 0), *, ball=True, **car):
    me = flat.PlayerInfo(**dict({"player_id": 99, "team": 0, "is_bot": True}, **car))
    other = flat.PlayerInfo(team=1, player_id=40, demolished_timeout=0.2)
    model = flat.GamePacket(
        match_info=flat.MatchInfo(seconds_elapsed=time, match_phase=phase),
        players=[other, me],
        teams=[flat.TeamInfo(i, scores[i]) for i in (1, 0)],
        balls=[flat.BallInfo(physics=flat.Physics(location=flat.Vector3(31, 42, 93)))] if ball else [],
    )
    return flat.GamePacket.unpack(model.pack())


class BotTests(TestCase):
    def setUp(self):
        self.bot = NormBot(AGENT_ID)
        self.bot.match_config = config.load_match_config(Path(__file__).resolve().parents[2] / "rlbot.toml")
        self.bot.index, self.bot.team, self.bot.player_id = 1, 0, 99
        with patch("bot.LiveLearning"), patch("bot.NeuralSeat"):
            self.bot.initialize()
        self.bot.finish_play = Mock(wraps=self.bot.finish_play)
        self.driver = self.bot.neural
        self.driver.shape = (1, 1)
        self.driver.step.return_value = Controls(1, -0.5, -1, 0.25, 0.5, True, True, True)

    def test_exhibition_config(self):
        match = self.bot.match_config
        self.assertEqual(match.launcher, flat.Launcher.Steam)
        self.assertFalse(match.enable_state_setting or match.freeplay or match.auto_save_replay)
        norm, opponent = match.player_configurations
        self.assertEqual((norm.team, opponent.team), (0, 1))
        self.assertIsInstance(norm.variety, flat.CustomBot)
        self.assertEqual(norm.variety.agent_id, AGENT_ID)
        self.assertIsInstance(opponent.variety, flat.PsyonixBot)
        self.assertEqual(opponent.variety.bot_skill, flat.PsyonixSkill.AllStar)

    def test_kickoff_observation_prediction_and_controls(self):
        self.bot.ball_prediction = flat.BallPrediction([
            flat.PredictionSlice(1 + i / 120, flat.Physics(location=flat.Vector3(0, i, 93)))
            for i in range(720)
        ])
        control = self.bot.get_output(packet(1, Phase.Kickoff, (4, 7), boost=21,
            physics=flat.Physics(rotation=flat.Rotator(0.1, 1.2, 0.3))))
        frame = self.driver.step.call_args.args[0]
        self.assertTrue(frame.kickoff and frame.me.grounded and frame.others[0].demolished)
        self.assertEqual((frame.me.id, frame.me.boost, frame.scores), (1, 21, (4, 7)))
        self.assertAlmostEqual(frame.me.yaw, 1.2)
        self.assertEqual(frame.ball, (31, 42, 93))
        self.assertEqual(len(frame.prediction), 60)
        self.assertEqual(frame.prediction[-1], (3, (0, 360, 93)))
        self.assertEqual(control.pack(), flat.ControllerState(1, -0.5, -1, 0.25, 0.5, True, True, True).pack())
        self.bot.get_output(packet(1.25, scores=(4, 7)))
        self.assertFalse(self.driver.step.call_args.args[0].prediction)

    def test_touch_counted_only_once(self):
        for t, stamp in [(1, 0.8), (1.1, 1.08), (1.1, 1.08), (1.2, 1.08), (1.3, 1.28)]:
            self.bot.get_output(packet(t, latest_touch=flat.Touch(stamp)))
        self.assertEqual([c.args[0].touched for c in self.driver.step.call_args_list], [False, True, False, True])

    def test_goal_explosion_delayed_score_replay_restart_and_end(self):
        self.bot.get_output(packet(1))
        for p in [packet(1.01, Phase.GoalScored, ball=False), packet(1.05, Phase.GoalScored, (0, 1), ball=False),
                  packet(1.12, Phase.Replay, (0, 1)), packet(4, Phase.Countdown, (0, 1))]:
            self.assertEqual(self.bot.get_output(p).pack(), flat.ControllerState().pack())
        self.bot.finish_play.assert_called_once_with((0, 1))
        self.driver.step.assert_called_once()
        self.bot.get_output(packet(8, Phase.Kickoff, (0, 1)))
        self.bot.get_output(packet(8.1, Phase.Ended, (0, 1)))
        self.bot.get_output(packet(8.2, Phase.Ended, (0, 1)))
        self.assertEqual(self.bot.finish_play.call_count, 2)
        self.bot.finish_play.assert_called_with((0, 1))
        self.bot.retire()
        self.bot.live.save.assert_called_once()

    def test_only_assigned_bot_in_active_play(self):
        for p in (packet(1, Phase.Paused), packet(1, demolished_timeout=1), packet(1, ball=False),
                  packet(1, is_bot=False), packet(1, player_id=33), packet(1, team=1), flat.GamePacket()):
            self.assertEqual(self.bot.get_output(p).pack(), flat.ControllerState().pack())
        self.driver.step.assert_not_called()
        self.assertEqual(output(Controls(float("nan"))).pack(), flat.ControllerState().pack())

    def test_interruptions_reset_without_awarding_a_goal(self):
        for p in (packet(1), packet(1.01, Phase.Paused), packet(2), packet(4, scores=(2, 0)),
                  packet(0), packet(0.1, demolished_timeout=1)):
            self.bot.get_output(p)
        self.bot.finish_play.assert_not_called()
        self.assertEqual(self.driver.reset.call_count, 4)

    def test_exhibition_packets_observe_goals_without_updating_the_rule_model(self):
        with TemporaryDirectory() as folder, patch("driver.PROMOTED", Path(folder) / "prior.json"):
            path = Path(folder) / "match.json"
            self.bot.live = LiveLearning(path=path, observations_only=True)
            start = flat.Physics(location=flat.Vector3(0, -4608, 17), rotation=flat.Rotator(yaw=1.571))
            first = self.bot.get_output(packet(0, Phase.Kickoff, physics=start, boost=33))
            self.assertGreater(first.throttle, 0)
            for i in range(1, 13):
                self.bot.get_output(packet(i / 10, physics=start))
            self.bot.get_output(packet(1.21, Phase.GoalScored, (1, 0), ball=False))
            self.bot.get_output(packet(1.22, Phase.Replay, (1, 0)))
            saved = Model.load(path)
            self.assertEqual(saved.counts["scored"], 1)
            self.assertEqual(saved.counts["updates"], 0)
            self.assertFalse(saved.values or saved.skills)
