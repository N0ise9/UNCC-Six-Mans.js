import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from arena import Controls
from neural_competition import report, source
from neural_match_probe import benchmark
from neural_play import Arena


TEACHER = dict(live={}, prior={}, replays={}, timing={})


class CompetitionTests(TestCase):
    def setUp(self):
        self.factory = self.enterContext(patch("neural_competition.NextoTeam"))
        self.factory.return_value.side_effect = lambda frames, reset: [Controls()] * len(frames)

    def test_ineligible_or_disabled_opponent_leaves_league_unchanged(self):
        with TemporaryDirectory() as folder:
            nexto = Path(folder) / "sparring" / "nexto"
            nexto.mkdir(parents=True)
            (nexto / "agent.py").write_text("invalid")
            self.assertIsNone(source(folder))
            with patch("neural_competition.available", return_value=True):
                self.assertEqual(source(folder), nexto)
                (nexto / "disabled").touch()
                self.assertIsNone(source(folder))
        field = Arena(3, Random(2), lane="matches")
        field.reset(TEACHER, [], [], {})
        self.assertIsNotNone(field.opposition)
        self.factory.assert_not_called()

    def test_rotation_and_actual_learner_inputs_survive_full_matches(self):
        for size in (1, 2, 3):
            field = Arena(size, Random(3), lane="matches")
            slots = 0
            for _ in range(2 * (6-size)):
                field.reset(TEACHER, [], [], {"sparring": "local"})
                if field.sparring.rival is None:
                    self.assertIsNotNone(field.opposition)
                    continue
                slots += 1
                self.assertIsNone(field.opposition)
                self.assertEqual(tuple(self.factory.call_args.args[2]), tuple(field.rival_slots))
                proposed = [Controls(throttle=-1., steer=1.) for _ in range(size)]
                with patch.object(field.sim, "step_neural", wraps=field.sim.step_neural) as step:
                    field.act_team(proposed)
                    self.assertEqual(step.call_args.args[field.team::2], tuple(proposed))
                field.ticks = field.length - 1
                field.scores = (1+field.team, 2-field.team)
                self.assertTrue(field.act_team(proposed)[1])
            self.assertEqual(slots, 2)
            row = report(field.stats, True)["rows"][size-1]
            self.assertEqual((row["games"], row["losses"], row["goalsFor"], row["goalsAgainst"]), (2, 2, 2, 4))
            self.assertFalse(any(k.startswith("league_") for k in field.stats))

    def test_failure_excludes_partial_fixture_and_preserves_learning(self):
        field = Arena(3, Random(4), lane="matches")
        field.reset(TEACHER, [], [], {"sparring": "local"})
        field.act_team([Controls()] * 3)
        field.sparring.rival.side_effect = ValueError("bad action")
        field.ticks = field.length - 1
        self.assertTrue(field.act_team([Controls()] * 3)[1])
        self.assertEqual(field.stats["sparring_failures"], 1)
        self.assertEqual(field.stats["sparring_3_games"], 0)
        self.assertIsNone(field.opposition)
        self.assertTrue(field.sparring.disabled)

    def test_short_play_retry_restores_prior_physics_and_cannot_requeue_itself(self):
        field = Arena(2, Random(4), lane="situations")
        settings = {"sparring": "local", "transfer": {}}
        field.sparring.delay = 0
        field.reset(TEACHER, [], [], settings)
        self.assertIsNotNone(field.joint)
        self.assertIsNone(field.sparring.rival)
        field.rng = Random(1)
        field.reset(TEACHER, [], [], settings)
        self.assertIsNotNone(field.sparring.rival)
        field.sim.reset("midfield")
        field.clock = 180.
        field.new_play()
        saved = field.sim.frame(0)
        original = field.sim
        team = field.team
        for _ in range(27):
            field.act_team([Controls(throttle=1.)] * 2)
        self.assertNotEqual(field.sim.frame(0).ball, saved.ball)
        field.scores = (team, 1-team)
        field.sparring.finish(field)
        self.assertIsNotNone(field.sparring.pending)
        field.reset(TEACHER, [], [], settings)
        self.assertEqual((field.team, field.ticks, field.length, field.clock), (team, 0, 105, 180.))
        self.assertEqual(field.sim.frame(0), saved)
        self.assertIsNot(field.sim._arena, original._arena)
        self.assertIsNone(field.sparring.pending)
        self.assertTrue(field.first and field.sparring.retry)
        for _ in range(27):
            field.act_team([Controls()] * 2)
        field.scores = (team, 1-team)
        field.sparring.finish(field)
        self.assertIsNone(field.sparring.pending)
        row = report(field.stats, True)["rows"][1]
        self.assertEqual((row["starts"], row["retries"], row["held"], row["conceded"]), (2, 1, 0, 2))
        self.assertEqual(row["games"], 0)

    def test_probe_swaps_sides_and_binds_the_actual_field(self):
        def idle():
            return lambda frames, reset: [Controls()] * len(frames)
        with patch("neural_sparring.NextoTeam", return_value=idle()) as opponent:
            row, = benchmark(idle, sizes=(2,), pairs=1, seconds=1, nexto="local")
            self.assertEqual(row["draws"], 2)
            self.assertEqual([list(call.args[2]) for call in opponent.call_args_list], [[1, 3], [0, 2]])
        with self.assertRaises(ValueError):
            benchmark(idle, idle, nexto="local")


@skipUnless(os.environ.get("NORM_TEST_NEXTO"), "Requires verified local opponent")
class InstalledOpponentTests(TestCase):
    def test_an_actual_team_in_an_inference_worker(self):
        torch.set_num_threads(1)
        field = Arena(3, Random(9), lane="matches")
        with torch.inference_mode():
            field.reset(TEACHER, [], [], {"sparring": Path(os.environ["NORM_TEST_NEXTO"])})
            for _ in range(80):
                field.act_team([Controls()] * 3)
        self.assertIsNotNone(field.sparring.rival)
        self.assertFalse(field.stats["sparring_failures"])
        self.assertTrue(any(field.sim.frame(i).me.boost != 33 for i in field.rival_slots))
