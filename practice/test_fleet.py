"""Exercise independent local car clients without opening an RLBot connection."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, get_ident
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from rlbot import flat

from bot import AGENT_ID, NormBot, Phase, main
from driver import LiveLearning
from fleet import Fleet, driving_lock
from policy import Model
from replay_prior import ReplayBook


LOCAL = {"RLBOT_SERVER_IP": "127.0.0.1", "RLBOT_SERVER_PORT": "23234", "RLBOT_AGENT_ID": AGENT_ID}


def packet(t, scores=(0, 0), phase=Phase.Active):
    # Two Blue Norms versus an Orange Norm and a human host.
    players = []
    for i, y in enumerate((-1200, 1400, -2400, 2800)):
        body = flat.Physics(location=flat.Vector3(0, y, 17),
                            rotation=flat.Rotator(yaw=pi / 2 if y < 0 else -pi / 2))
        players.append(flat.PlayerInfo(player_id=100 + i, team=i % 2, is_bot=i != 3, physics=body,
                                       air_state=flat.AirState.OnGround, boost=70))
    return flat.GamePacket(
        match_info=flat.MatchInfo(seconds_elapsed=t, match_phase=phase),
        players=players, teams=[flat.TeamInfo(i, scores[i]) for i in (0, 1)],
        balls=[flat.BallInfo(physics=flat.Physics(location=flat.Vector3(0, 0, 93)))],
    )


class FleetTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.matches = self.home / "matches.json"
        self.output = Mock()
        self.book = ReplayBook(self.home / "replays.json")
        self.fleet = Fleet(LiveLearning(self.matches, self.book, self.output))

    def assign(self, bot, slot):
        bot.match_config = flat.MatchConfiguration(game_mode=flat.GameMode.Soccar)
        bot.index, bot.team, bot.player_id = slot, slot % 2, 100 + slot
        bot.initialize()
        bot.driver.policy.explore = 0
        return bot

    def bot(self, slot):
        return self.assign(NormBot(AGENT_ID, self.fleet), slot)

    def test_report_only_individually_verified_clients(self):
        blue, orange, human = (self.bot(i) for i in (0, 1, 3))
        human.get_output(packet(0))
        orange.get_output(packet(0, phase=Phase.Paused))
        self.output.publish.assert_not_called()
        blue.get_output(packet(0))
        self.assertEqual(self.output.publish.call_args.kwargs["copies"], (1, 0))
        duplicate = self.bot(0)
        duplicate.get_output(packet(0))
        self.assertIsNone(duplicate.previous)
        orange.get_output(packet(0))
        self.assertEqual(self.output.publish.call_args.kwargs["copies"], (1, 1))
        orange.player_id += 1
        orange.get_output(packet(0.1))
        blue.get_output(packet(0.1))
        self.assertEqual(self.output.publish.call_args.kwargs["copies"], (1, 0))
        blue.retire()
        self.assertEqual(self.fleet.copies(), (0, 0))

    def test_three_concurrent_clients_one_goal_three_returns_and_one_save(self):
        model = self.fleet.live.model
        model.counts["scored"] = 9
        bots = [self.bot(i) for i in (0, 1, 2)]
        for bot in bots:
            self.assertIs(bot.driver.policy.model, model)
            self.assertIs(bot.driver.reader.book, self.book)
            bot.driver.policy.observe = Mock(wraps=bot.driver.policy.observe)
        for field in ("controls", "reader", "policy"):
            self.assertEqual(len({id(getattr(bot.driver, field)) for bot in bots}), 3)
        for field in ("history", "rng"):
            self.assertEqual(len({id(getattr(bot.driver.policy, field)) for bot in bots}), 3)

        with patch.object(model, "save", wraps=model.save) as saved, ThreadPoolExecutor(3) as workers:
            for t, scores, phase in [(0, (0, 0), Phase.Active), (0.4, (0, 0), Phase.Active),
                                     (0.45, (1, 0), Phase.GoalScored), (0.55, (1, 0), Phase.Replay)]:
                list(workers.map(lambda bot: bot.get_output(packet(t, scores, phase)), bots))
            saved.assert_called_once_with(self.matches)
            self.assertEqual(self.output.publish.call_args.kwargs["copies"], (2, 1))
            for bot in bots:
                _, reward, following = bot.driver.policy.observe.call_args.args
                self.assertIsNone(following)
                self.assertGreater(reward if bot.team == 0 else -reward, 0)
            list(workers.map(lambda bot: bot.retire(), bots))
            self.assertEqual(saved.call_count, 1)
        resumed = Model.load(self.matches)
        self.assertEqual(resumed.counts["self_play_goals"], 1)
        self.assertEqual((resumed.counts["scored"], resumed.counts["conceded"]), (9, 0))
        self.assertEqual(resumed.counts["updates"], 6)
        reads = sum(row[0] + row[3] for key, row in resumed.skills.items() if key.startswith("read/"))
        self.assertEqual(reads, 4)  # one per observed player, even from three perspectives
        self.assertEqual(LiveLearning(self.matches).model, resumed)

    def test_all_cars_receive_the_same_promoted_model_and_keep_individual_history(self):
        bots = [self.bot(i) for i in (0, 1)]
        for bot in bots:
            bot.get_output(packet(0))
        prior = Model({"1/space/0/strike": (1.0, 10)})
        prior.counts.update(updates=10, drills=1)
        prior.save(self.home / "validated.json")
        for i in range(1, 26):
            for bot in bots:
                bot.get_output(packet(i * 0.4))
        self.assertIs(bots[0].driver.policy.prior, bots[1].driver.policy.prior)
        self.assertEqual(bots[1].driver.policy.prior, prior)
        self.assertTrue(all(bot.driver.policy.history for bot in bots))
        bots[0].retire()
        partial = Model.load(self.matches)
        bots[1].get_output(packet(10.1, (0, 1), Phase.GoalScored))
        bots[1].retire()
        saved = Model.load(self.matches)
        self.assertGreater(saved.counts["updates"], partial.counts["updates"])
        self.assertEqual(saved.counts["self_play_goals"], 1)

    def test_repeated_scores_on_a_new_clock_and_retirement(self):
        bots = [self.bot(i) for i in (1, 0)]
        for clock in (25, 0):
            for bot in bots:
                bot.get_output(packet(clock))
            for bot in reversed(bots):
                bot.get_output(packet(clock + 0.1, (1, 0), Phase.GoalScored))
                bot.get_output(packet(clock + 0.15, (1, 0), Phase.GoalScored))
        self.assertEqual(Model.load(self.matches).counts["self_play_goals"], 2)
        self.assertEqual(Model.load(self.matches).counts["updates"], 4)

    def test_default_invocation_runs_one_regular_client(self):
        with patch.dict(os.environ, LOCAL), patch.object(NormBot, "run", autospec=True) as run, \
                patch("bot.Fleet") as fleet, patch("bot.driving_lock", side_effect=lambda: driving_lock(self.home)):
            os.environ.pop("NORM_CARS", None)
            main()
        fleet.assert_not_called()
        run.assert_called_once()
        self.assertIsNone(run.call_args.args[0].fleet)

    def test_one_worker_per_assignment_and_one_owner(self):
        workers = set()
        slots, gate = count(), Barrier(3, timeout=4)

        def run(bot, *, wants_match_communications, wants_ball_predictions):
            self.assertTrue(wants_ball_predictions and not wants_match_communications)
            self.assertIs(bot.fleet, self.fleet)
            self.assign(bot, next(slots))
            workers.add(get_ident())
            gate.wait()
            bot.get_output(packet(0))
            gate.wait()
            bot.retire()

        with patch.dict(os.environ, {**LOCAL, "NORM_CARS": "3"}), patch.object(NormBot, "run", run), \
                patch("bot.Fleet", return_value=self.fleet) as fleet, \
                patch("bot.driving_lock", side_effect=lambda: driving_lock(self.home)):
            main()
        fleet.assert_called_once()
        self.assertEqual(len(workers), 3)
        self.assertEqual(self.fleet.copies(), (0, 0))
        self.output.close.assert_called_once()

    def test_invalid_assignments_never_start_a_session(self):
        with patch("bot.driving_lock") as lock:
            for override in ({"NORM_CARS": "0"}, {"NORM_CARS": "9"}, {"NORM_CARS": "2.5"},
                             {"RLBOT_SERVER_IP": "192.0.2.1"}, {"RLBOT_SERVER_PORT": "0"},
                             {"RLBOT_AGENT_ID": "another/agent"}):
                with patch.dict(os.environ, {**LOCAL, **override}), self.assertRaises(SystemExit):
                    main()
            lock.assert_not_called()

    @skipUnless(sys.platform == "win32", "Windows uses the process lock")
    def test_handoff_refuses_overlapping_writers_and_releases_after_exit(self):
        with driving_lock(self.home):
            with self.assertRaises(RuntimeError), driving_lock(self.home, timeout=0):
                self.fail("Two writers acquired the same checkpoint")
        with driving_lock(self.home, timeout=0):
            self.assertTrue((self.home / "driving.lock").exists())
