"""Exercise approved-controller handoff without an RLBot connection or training environment."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from rlbot import flat

from bot import AGENT_ID, NormBot, Phase, flip
from driver import LiveLearning
from fleet import Fleet
from exhibition import lan_match
from lan_teams import seats
from neural_features import WIDTH, VERSION, V3_WIDTH
from neural_live import driver_path, load_approved, logits, ready
from policy import Model
from telemetry import LiveCounters
from tests.runtime.test_bot import packet, tensors
from tests.runtime.test_fleet import packet as team_packet


class NeuralDrivingTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.path = self.home / "neural" / "approved.npz"
        self.path.parent.mkdir()
        self.matches = self.home / "matches.json"
        self.telemetry = Mock()

    def export(self, generation=1, throttle=2, size=None):
        temp = self.path.with_name("new.npz")
        path, data = self.path, tensors(generation, throttle)
        if size is not None:
            path = path.with_name(f"approved-{size}.npz")
            data["size"] = np.int64(size)
        np.savez(temp, **data)
        os.replace(temp, path)

    def bot(self, fleet=None, index=1, output=None):
        client = NormBot(AGENT_ID, fleet)
        client.match_config = flat.MatchConfiguration(game_mode=flat.GameMode.Soccar)
        client.index = index
        client.team, client.player_id = (index % 2, 100 + index) if fleet else (0, 99)
        live = LiveLearning(path=self.matches, telemetry=output or self.telemetry, observations_only=True)
        with patch("bot.LiveLearning", return_value=live):
            client.initialize()
        return client

    def test_reject_corrupt_oversized_unexpected_and_nonfinite_exports(self):
        for key, value in [
            ("version", np.int64(VERSION + 1)), ("generation", np.int64(0)), ("version", np.float32(1)),
            ("trunk.0.weight", np.zeros(1)), ("prior", np.zeros((8, 3), dtype=object)),
            ("prior", np.full((8, 3), np.nan, dtype=np.float32)), ("extra", np.zeros(3)),
            ("actor.bias", np.zeros((3, 8), dtype=np.float32)),
            ("actor.weight", np.zeros((24, 128), dtype=np.float32)),
            ("future.weight", np.zeros((9, 128), dtype=np.float32)),
            ("future.bias", np.zeros(9, dtype=np.float32)),
        ]:
            with self.subTest(key=key):
                np.savez(self.path, **(tensors() | {key: value}))
                with self.assertRaises(ValueError):
                    load_approved(self.path)
        self.path.write_bytes(bytes(1_200_001))
        with self.assertRaises(ValueError):
            load_approved(self.path)
        self.path.write_bytes(b"broken")
        bot = self.bot()
        self.assertEqual(bot.get_output(packet(1)).pack(), flat.ControllerState().pack())
        self.assertFalse(bot.drove_neural)
        self.assertFalse(hasattr(bot, "driver"))

    def test_approved_only_at_new_play_and_safe_fallback(self):
        bot = self.bot()
        np.savez(self.path.with_name("candidate.npz"), **tensors())
        bot.get_output(packet(0))
        self.assertFalse(bot.drove_neural)
        self.export()
        for p in [packet(.1), packet(.2, Phase.Paused), packet(.3), packet(.4, demolished_timeout=1), packet(.5)]:
            bot.get_output(p)
            self.assertFalse(bot.drove_neural)
        first = bot.get_output(packet(1, Phase.Kickoff))
        self.assertTrue(bot.drove_neural)
        self.assertEqual((first.throttle, first.jump, first.handbrake), (1, True, True))
        self.export(2, 0)
        for t in [1.2, 1.6, 2.0]:
            self.assertEqual(bot.get_output(packet(t)).throttle, 1)
        bot.get_output(packet(2.1, Phase.Countdown))
        self.assertEqual(bot.get_output(packet(3, Phase.Kickoff)).throttle, -1)
        self.assertEqual(self.telemetry._queue.call_args.args[1]["generation"], 2)
        self.path.write_bytes(b"broken")
        self.assertEqual(bot.get_output(packet(3.1)).throttle, -1)
        bot.get_output(packet(4, Phase.Kickoff))
        self.assertFalse(bot.drove_neural)
        self.assertIsNone(self.telemetry._queue.call_args.args[1]["generation"])

    def test_team_kickoff_respects_human_spawn_and_releases_before_next_decision(self):
        def play(t, mine, human, phase=Phase.Kickoff, speed=0):
            def player(id_, team, pos):
                return flat.PlayerInfo(team=team, player_id=id_, is_bot=id_ != 100, boost=33,
                                       air_state=flat.AirState.OnGround, physics=flat.Physics(
                                           location=flat.Vector3(*pos, 17)))
            players = [player(98, 1, (0, 4608)), player(99, 0, mine), player(100, 0, human),
                       player(101, 1, (256, 3840))]
            ball = flat.Physics(location=flat.Vector3(0, 0, 93), velocity=flat.Vector3(0, speed, 0))
            return bot.get_output(flat.GamePacket(
                match_info=flat.MatchInfo(seconds_elapsed=t, match_phase=phase), players=players,
                teams=[flat.TeamInfo(i, 0) for i in (0, 1)], balls=[flat.BallInfo(physics=ball)]))

        # This export would reverse, jump and powerslide with either spawn.
        self.export(55, throttle=0)
        bot = self.bot()
        start = play(1, (-256, -3837), (256, -3840))
        self.assertFalse(start.boost or start.jump or start.handbrake)
        self.assertGreater(start.throttle, 0)
        self.assertEqual(bot.neural.kickoff.role, 1)
        # The human stays the taker even if Norm pulls ahead.
        self.assertFalse(play(1.1, (-180, -3200), (256, -3820)).boost)
        normal = play(1.11, (-180, -3200), (256, -3820), phase=Phase.Active)
        self.assertEqual((normal.throttle, normal.jump, normal.handbrake), (-1, True, True))
        self.assertIsNone(bot.neural.kickoff.start)
        self.assertEqual(bot.neural.history[-1][V3_WIDTH+5], -1)

        for mine, human in (((2048, -2560), (-2048, -2560)),
                            ((-2048, -2560), (256, -3840))):
            play(2, mine, human, Phase.Countdown)
            start = play(3, mine, human)
            self.assertEqual(bot.neural.kickoff.role, 0)
            self.assertTrue(start.boost)
            self.assertEqual(start.throttle, 1)
            # A phase packet may lag the first impact.
            self.assertEqual(play(3.01, mine, human, speed=800).throttle, -1)
            self.assertIsNone(bot.neural.kickoff.start)

    def test_export_is_bound_to_its_approved_mode(self):
        path = self.path.with_name("approved-1.npz")
        self.export(7, size=1)
        generation, weights = load_approved(path)
        self.assertEqual(generation, 7)
        self.assertNotIn("size", weights)
        with self.assertRaises(ValueError):
            load_approved(path, size=2)
        temp = self.path.with_name("new.tmp")
        path.rename(temp)
        self.assertEqual(load_approved(temp, size=1)[0], 7)
        with self.assertRaises(ValueError):
            load_approved(temp, size=3)
        temp.rename(self.path)
        with self.assertRaises(ValueError):
            load_approved(self.path)
        for metadata in [{}, {"size": np.int64(2)}, {"size": np.float32(1)}, {"size": np.array([1])}]:
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                np.savez(path, **tensors(), **metadata)
                load_approved(path)

    def test_mode_change_drops_held_command_and_selects_only_compatible_controller(self):
        def play(t, size, phase=Phase.Active):
            game = packet(t, phase)
            others = [flat.PlayerInfo(team=i % 2) for i in range(2 * (size - 1))]
            return flat.GamePacket(match_info=game.match_info, teams=game.teams, balls=game.balls,
                                   players=[*game.players, *others])

        self.export(15, size=1)
        self.export(19, throttle=0, size=2)
        bot = self.bot()
        self.assertEqual(bot.get_output(play(0, 1)).throttle, 1)
        self.assertEqual(self.telemetry._queue.call_args.args[1]["size"], 1)
        self.assertEqual(bot.get_output(play(.01, 2)).throttle, -1)
        self.assertTrue(bot.drove_neural)
        self.assertEqual(bot.neural.model[0], 19)
        self.assertEqual(bot.get_output(play(.3, 2, Phase.Kickoff)).throttle, -1)
        receipt = self.telemetry._queue.call_args.args[1]
        self.assertEqual((receipt["generation"], receipt["size"]), (19, 2))
        bot.get_output(play(.4, 2))
        bot.get_output(play(.5, 3, Phase.Kickoff))
        self.assertFalse(bot.drove_neural)
        self.export(25, size=3)
        bot.get_output(play(.6, 3))
        self.assertFalse(bot.drove_neural)
        bot.get_output(play(.7, 3, Phase.Kickoff))
        receipt = self.telemetry._queue.call_args.args[1]
        self.assertEqual((receipt["generation"], receipt["size"]), (25, 3))
        # A lineup may change while the match clock still has the same value.
        self.assertEqual(bot.get_output(play(.7, 2)).pack(), flat.ControllerState().pack())
        self.assertFalse(bot.drove_neural)

    def test_missing_or_corrupt_mode_can_use_valid_global_approval(self):
        self.export(4)
        self.export(9, throttle=0, size=2)
        bot = self.bot()
        bot.get_output(packet(0))
        self.assertEqual(bot.neural.model[0], 4)
        self.export(7, throttle=0, size=1)
        bot.get_output(packet(.1, Phase.Kickoff))
        self.assertEqual(bot.neural.model[0], 7)
        os.replace(self.path.with_name("approved-2.npz"), self.path.with_name("approved-1.npz"))
        bot.get_output(packet(.2))
        self.assertEqual(bot.neural.model[0], 7)
        self.assertEqual(bot.get_output(packet(.3, Phase.Kickoff)).throttle, 1)
        self.assertEqual(bot.neural.model[0], 4)

    def test_decision_rate_history_and_short_touches_between_decisions(self):
        self.export()
        bot = self.bot()
        with patch("neural_live.logits", wraps=logits) as run:
            for i in range(120):
                touch = flat.Touch(1 + 3/120) if i == 3 else None
                bot.get_output(packet(1 + i / 120, boost=i % 100, latest_touch=touch))
            self.assertEqual(run.call_count, 15)
            rows = [call.args[1] for call in run.call_args_list]
            self.assertEqual([int(row[8]) for row in rows[:4]], [0, 1, 0, 0])
            for i, row in enumerate(rows):
                np.testing.assert_array_equal(row[WIDTH:], rows[max(0, i - 2)][:WIDTH])
            bot.get_output(packet(2, Phase.Paused))
            bot.get_output(packet(2.01))
            row = run.call_args.args[1]
            np.testing.assert_array_equal(row[:WIDTH], row[WIDTH:])

    def test_physics_inputs_and_controller_capacity(self):
        self.export()
        bot = self.bot()
        bot.field_info = flat.FieldInfo(boost_pads=[
            flat.BoostPad(flat.Vector3(10, 20, 17), False), flat.BoostPad(flat.Vector3(30, 40, 17), True)])
        self.assertTrue(flip(flat.PlayerInfo(air_state=flat.AirState.InAir, dodge_timeout=-1)))
        self.assertFalse(flip(flat.PlayerInfo(air_state=flat.AirState.InAir, has_jumped=True, dodge_timeout=-1)))
        self.assertFalse(flip(flat.PlayerInfo(air_state=flat.AirState.InAir, has_dodged=True)))

        def play(size, extra=0):
            players = list(packet(1).players) + [flat.PlayerInfo(team=i % 2) for i in range(2 * (size - 1) + extra)]
            return flat.GamePacket(match_info=flat.MatchInfo(seconds_elapsed=size, game_time_remaining=85,
                                                           match_phase=Phase.Kickoff),
                                   players=players, teams=packet(1).teams,
                                   balls=[flat.BallInfo(physics=flat.Physics(angular_velocity=flat.Vector3(2, 3, 4)))],
                                   boost_pads=[flat.BoostPadState(False, 1.5), flat.BoostPadState(False, 5.)])
        for size in (1, 2, 3, 4):
            bot.get_output(play(size))
            self.assertEqual(bot.drove_neural, size <= 3)
        frame = bot.previous
        self.assertEqual(frame.pads, ((10, 20, False, 2.5), (30, 40, True, 5.)))
        self.assertEqual((frame.remaining, frame.spin, frame.flip_available), (85, (2, 3, 4), True))
        bot.get_output(play(2, 1))
        self.assertTrue(bot.drove_neural)
        self.assertIsNone(bot.neural.size)

    def test_real_dashboard_receipt_and_no_scripted_learning_from_neural_inputs(self):
        self.export(9)
        telemetry = LiveCounters(self.home / "live.json")
        self.addCleanup(telemetry.close)
        bot = self.bot(output=telemetry)
        with patch("driver.Driver") as scripted:
            for t in [1, 1.4, 1.8]:
                bot.get_output(packet(t))
            scripted.assert_not_called()
        bot.get_output(packet(1.9, Phase.GoalScored, (1, 0), ball=False))
        bot.get_output(packet(2, Phase.Replay, (1, 0)))
        telemetry.close()
        receipt = json.loads(self.path.with_name("live.json").read_bytes())
        self.assertEqual(set(receipt), {"version", "pid", "generation", "updated"})
        self.assertEqual(receipt["pid"], os.getpid())
        self.assertIsNone(receipt["generation"])
        self.assertTrue((self.home / "live.json").exists())
        model = Model.load(self.matches)
        self.assertEqual(model.counts["scored"], 1)
        self.assertEqual(model.counts["updates"], 0)
        self.assertFalse(model.values or model.skills)

    def test_fleet_shares_weights_with_independent_history_and_counts_one_goal(self):
        self.export(1, size=2)
        fleet = Fleet(LiveLearning(self.matches, telemetry=self.telemetry))
        cars = [self.bot(fleet, index) for index in (0, 1)]
        with patch("neural_live.load_approved", wraps=load_approved) as load:
            self.assertEqual(cars[0].get_output(team_packet(0)).throttle, 1)
            self.export(2, 0, size=2)
            self.assertEqual(cars[1].get_output(team_packet(0)).throttle, 1)
            load.assert_called_once()
        self.assertIsNot(cars[0].neural.history[0], cars[1].neural.history[0])
        for bot in cars:
            bot.get_output(team_packet(.1, (1, 0), Phase.GoalScored))
        saved = Model.load(self.matches)
        self.assertEqual(saved.counts["self_play_goals"], 1)
        self.assertEqual(saved.counts["updates"], 0)
        self.assertIsNone(self.telemetry._queue.call_args.args[1]["generation"])
        for bot in cars:
            self.assertEqual(bot.get_output(team_packet(2, (1, 0), Phase.Kickoff)).throttle, -1)

    def exhibition(self, count=6):
        self.export(22)
        self.path.replace(self.path.with_name("exhibition.npz"))
        fleet = Fleet(LiveLearning(self.matches, telemetry=self.telemetry))
        cars = [self.bot(fleet, i) for i in range(count)]
        config = lan_match((0, 1) * (count // 2))
        for i, entry in enumerate(config.player_configurations):
            entry.player_id = 100 + i
        for bot in cars:
            bot.match_config = config

        def play(now, scores=(0, 0), guest=False, phase=Phase.Active):
            packet = flat.GamePacket(match_info=flat.MatchInfo(seconds_elapsed=now, match_phase=phase),
                                     players=[flat.PlayerInfo(player_id=i+100, is_bot=not (guest and i == count - 1),
                                                              team=i % 2) for i in range(count)],
                                     teams=[flat.TeamInfo(i, scores[i]) for i in (0, 1)],
                                     balls=[flat.BallInfo(physics=flat.Physics(location=flat.Vector3(0, 0, 93)))])
            for bot in reversed(cars):
                bot.get_output(packet)
            return [i for i, bot in enumerate(cars) if bot.drove_neural]
        return cars, play

    def test_versioned_exhibition_is_preferred_and_pinned_for_the_current_match(self):
        cars, play = self.exhibition()
        path = driver_path(self.path.with_name("exhibition.npz"))
        np.savez(path, **tensors(40))
        self.assertEqual(len(play(6)), 6)
        self.assertEqual({c.neural.model[0] for c in cars}, {40})
        np.savez(path, **tensors(41))
        play(7, (1, 0), phase=Phase.Kickoff)
        self.assertEqual({c.neural.model[0] for c in cars}, {40})
        play(8, phase=Phase.Ended)
        play(.1, phase=Phase.Kickoff)
        self.assertEqual({c.neural.model[0] for c in cars}, {41})

    def test_explicit_generations_follow_team_and_never_substitute_a_missing_pin(self):
        cars, play = self.exhibition()
        pins = self.path.parent / "lan" / "pins"
        pins.mkdir(parents=True)
        np.savez(pins / "41.npz", **tensors(41))
        np.savez(pins / "42.npz", **tensors(42, throttle=0))
        teams = (0, 1) * 3
        for choices, expected in [(("norm-41", "norm-42"), [41, 42]),
                                  (("norm-42", "norm"), [42, 22]),
                                  (("norm", "norm-99"), [22, None])]:
            cfg = lan_match(teams, players=seats(teams, choices))
            for i, (bot, p) in enumerate(zip(cars, cfg.player_configurations)):
                p.player_id = 100 + i
                bot.match_config = cfg
            play(6)
            self.assertEqual([b.neural.model[0] if b.drove_neural else None for b in cars], expected * 3)
            self.assertIsNone(cars[0].neural.approved.exhibition.receipt())
            self.assertEqual(cars[0].neural.approved.exhibition.assigned(), expected)
            play(7, phase=Phase.Ended)
            self.assertEqual(cars[0].neural.approved.exhibition.assigned(), expected)

    def test_lan_single_car_uses_latest_by_default_and_honors_exhibition_opt_out(self):
        self.export(10)
        np.savez(driver_path(self.path.with_name("exhibition.npz")), **tensors(31))
        with patch.dict(os.environ, NORM_LAN_LATEST="1"):
            car = self.bot()
            car.get_output(packet(1))
            self.assertEqual(car.neural.model[0], 31)
            self.path.with_name("exhibition.disabled").touch()
            car = self.bot()
            car.get_output(packet(1))
            self.assertEqual(car.neural.model[0], 10)

    def test_all_assigned_cars_use_latest_in_verified_self_play_and_yield_to_humans(self):
        for size in (1, 2, 3):
            with self.subTest(size=size):
                cars, play = self.exhibition(size * 2)
                self.export(10, throttle=0, size=size)
                seats = list(range(2 * size))
                self.assertEqual(play(12), seats)
                self.assertEqual(play(12.1, (1, 0), phase=Phase.GoalScored), [])
                self.assertEqual(play(20, (1, 0), phase=Phase.Kickoff), seats)
                roster = cars[0].neural.approved.exhibition.receipt()
                self.assertEqual(roster["generation"], 22)
                self.assertEqual([c["number"]-1 for c in roster["cars"] if c["neural"]], seats)
                self.assertEqual(play(20.1, (1, 0), guest=True), seats[:-1])
                self.assertIsNone(cars[0].neural.approved.exhibition.receipt())
                self.assertEqual({c.neural.model[0] for c in cars if c.drove_neural}, {10})

    def test_human_games_prefer_approved_and_report_preview_when_unapproved(self):
        self.export(22)
        self.path.rename(self.path.with_name("exhibition.npz"))
        bot = self.bot()
        bot.get_output(packet(1))
        self.assertTrue(bot.drove_neural)
        self.assertTrue(self.telemetry._queue.call_args.args[1]["preview"])
        self.export(12)
        bot.get_output(packet(1.2, Phase.Replay))
        bot.get_output(packet(1.4))
        self.assertEqual(bot.neural.model[0], 12)
        self.assertNotIn("preview", self.telemetry._queue.call_args.args[1])

    def test_preflight_ignores_missing_corrupt_oversized_and_wrong_mode_models(self):
        root = self.path.parent
        self.assertFalse(ready(root, (0, 1)))
        self.path.write_bytes(b"broken")
        self.assertFalse(ready(root, (0, 1)))
        self.path.write_bytes(bytes(800_001))
        self.assertFalse(ready(root, (0, 1)))
        self.export(10, size=1)
        self.assertTrue(ready(root, (0, 1)))
        self.assertFalse(ready(root, (0, 0, 1)))
        self.assertFalse(ready(root, (0, 1) * 3, True))
        self.export(12)
        self.path.rename(root / "exhibition.npz")
        self.assertTrue(ready(root, (0, 0, 1)))
        self.assertTrue(ready(root, (0, 1) * 3, True))
        self.assertFalse(ready(root, (0, 1) * 4, True))
        (root / "exhibition.disabled").touch()
        self.assertFalse(ready(root, (0, 0, 1)))
        self.assertFalse(ready(root, (0, 1) * 3, True))
        self.assertTrue(ready(root, (0, 1), True))
        self.assertTrue(ready(root, ()))

    def test_approved_only_mode_uses_approval_even_in_self_play(self):
        cars, play = self.exhibition()
        (self.path.parent / "exhibition.disabled").touch()
        self.assertEqual(play(1), [])
        self.export(10, size=3)
        self.assertEqual(play(2, phase=Phase.Kickoff), list(range(6)))
        self.assertEqual({c.neural.model[0] for c in cars}, {10})

    def test_invalid_output_never_invokes_rule_controller(self):
        self.export()
        bot = self.bot()
        self.assertEqual(bot.get_output(packet(1)).throttle, 1)
        with patch("driver.Driver") as scripted, patch("neural_live.logits", side_effect=ValueError()):
            self.assertEqual(bot.get_output(packet(1.1)).pack(), flat.ControllerState().pack())
            self.assertFalse(bot.drove_neural)
            bot.get_output(packet(1.2, Phase.GoalScored, (1, 0)))
            scripted.assert_not_called()
        self.assertFalse(self.matches.exists())
