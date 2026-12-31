import os
from collections import Counter
from random import Random
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from arena import Controls
from neural_ladder import HOLDS, WINDOW, Ladder, report
from neural_play import Arena
from neural_sparring import NextoTeam


TEACHER = dict(live={}, prior={}, replays={}, timing={})
LEVELS = dict(gameplay=True, retention=True, finishing=True, sparring="local", ladder={})


class LadderTests(TestCase):
    def setUp(self):
        self.field = SimpleNamespace(lane="situations", match=False, team=1, stats=Counter(),
                                     attack=SimpleNamespace(stages=set()), conversion=SimpleNamespace(scored=False),
                                     sparring=SimpleNamespace(retry=False, rival=None))
        self.ladder = Ladder(2)
        self.rival = Mock()

    def start(self):
        self.field.sparring.rival = self.ladder.begin(self.rival, self.field)
        return self.field.sparring.rival

    def play(self, outcome="draw"):
        self.start()
        self.field.scores = (int(outcome == "loss"), int(outcome in ("goal", "buildup", "unearned")))
        self.field.conversion.scored = outcome == "goal"
        self.field.attack.stages = {"goals"} if outcome == "buildup" else {"advanced", "shots"}
        return self.ladder.finish(self.field)

    def test_each_seat_commits_its_own_move_and_refreshes_after_reset_or_respawn(self):
        frames = [SimpleNamespace(me=SimpleNamespace(id=i, demolished=False)) for i in (0, 2)]
        moves = [Controls(jump=True), Controls(throttle=1.)]
        self.rival.side_effect = [moves, moves[::-1], moves, moves, moves, moves]
        team = self.start()
        team(frames, True).clear()
        for _ in range(HOLDS[0]-1):
            self.assertEqual(team(frames, False), moves)
        self.rival.assert_called_once_with(frames, True)
        self.assertEqual(team(frames, False), moves[::-1])
        self.rival.assert_called_with(frames, False)
        self.assertEqual(team(frames, True), moves)
        for demolished in (True, False):
            frames[0].me.demolished = demolished
            team(frames, False)
        self.start()(frames, False)
        self.assertEqual([call.args[1] for call in self.rival.call_args_list], [True, False] + [True]*4)

    def test_failed_replaced_or_ineligible_teams_cannot_supply_results(self):
        self.start()
        self.field.sparring.rival = None
        self.assertFalse(self.ladder.finish(self.field))
        self.start()
        self.field.sparring.rival = self.rival
        self.assertFalse(self.ladder.finish(self.field))
        for match, retry in ((True, False), (False, True)):
            self.field.match, self.field.sparring.retry = match, retry
            self.assertIs(self.start(), self.rival)
            self.assertFalse(self.ladder.finish(self.field))
        self.assertIsNone(self.ladder.begin(None, self.field))
        self.assertFalse(self.field.stats)

    def test_requires_recent_earned_goals_and_accounts_for_concessions(self):
        self.play("goal")
        for _ in range(WINDOW):
            self.play("unearned")
        self.play("buildup")
        self.assertEqual(self.ladder.level, 1)  # Earlier goal has expired.
        for _ in range(3):
            self.play("loss")
        self.play("goal")
        self.assertEqual(self.ladder.level, 1)
        self.play("goal")
        self.assertEqual(self.ladder.level, 2)
        self.assertFalse(self.ladder.finish(self.field))
        row = next(r for r in report(self.field.stats, True)["rows"] if r["starts"])
        self.assertEqual(row, dict(size=2, level=1, hold=HOLDS[0], starts=WINDOW+7,
                                  forwards=WINDOW+7, scored=WINDOW+4, earned=4, conceded=3,
                                  promoted=1, demoted=0))

    def test_fresh_window_per_level_and_per_size_warm_start(self):
        for level, hold in enumerate(HOLDS, 1):
            self.assertEqual(self.ladder.level, level)
            self.assertEqual(self.start() is self.rival, hold == 1)
            for _ in range(WINDOW-1):
                self.assertEqual(self.play("goal"), hold > 1)
            self.assertEqual(self.ladder.level, level)
            self.assertEqual(self.play("goal"), hold > 1)
        self.assertEqual(Ladder(1, self.field.stats).level, 1)
        self.assertEqual(Ladder(2, self.field.stats).level, len(HOLDS))
        self.ladder = Ladder(2, self.field.stats)
        for _ in range(WINDOW):
            self.assertFalse(self.play("loss"))
        self.assertEqual(Ladder(2, self.field.stats).level, len(HOLDS)-1)
        self.assertTrue(self.play())


class IntegrationTests(TestCase):
    def test_short_loss_records_separately_but_retry_uses_full_strength(self):
        field = Arena(2, Random(4), lane="situations")
        with patch("neural_competition.NextoTeam") as factory:
            team = factory.return_value
            team.return_value = [Controls()] * 2
            field.sparring.delay = 0
            field.reset(TEACHER, [], [], LEVELS)
            field.sim.reset("midfield")
            field.clock = 180.
            field.new_play()
            field.length = 27
            commands = [Controls(throttle=-1.), Controls(steer=1.)]
            with patch.object(field.sim, "step_neural", wraps=field.sim.step_neural) as step:
                field.act_team(commands)
                self.assertEqual(step.call_args.args[field.team::2], tuple(commands))
            for _ in range(field.length-2):
                self.assertFalse(field.act_team(commands)[1])
            field.scores = (field.team, 1-field.team)
            self.assertTrue(field.act_team(commands)[1])
            self.assertEqual(team.call_count, 3)
            self.assertEqual(field.stats["ladder_2_1_conceded"], 1)
            self.assertFalse(field.stats["sparring_2_starts"])
            self.assertFalse(field.stats["sparring_2_games"])
            field.budget.retries = 105
            field.reset(TEACHER, [], [], LEVELS)
            self.assertTrue(field.sparring.retry)
            self.assertIs(field.sparring.rival, team)
            field.length = 2
            for _ in range(2):
                field.act_team(commands)
            self.assertEqual(team.call_count, 5)
            self.assertEqual(field.stats["ladder_2_1_starts"], 1)
            self.assertEqual(field.stats["sparring_2_starts"], 1)
            self.assertEqual(field.stats["sparring_2_retries"], 1)

    def test_regulation_and_disabled_training_always_use_the_original_team(self):
        with patch("neural_competition.NextoTeam") as factory:
            for lane in ("matches", "situations"):
                field = Arena(3, Random(2), lane=lane)
                levels = LEVELS.copy()
                if lane == "situations":
                    del levels["ladder"]
                field.sparring.delay = 0
                field.reset(TEACHER, [], [], levels)
                self.assertIs(field.sparring.rival, factory.return_value)
                self.assertIsNone(field.ladder)

    def test_top_level_is_full_strength_short_play_and_a_partial_failure_is_excluded(self):
        counts = {f"ladder_1_{level}_promoted": 1 for level in range(1, len(HOLDS))}
        with patch("neural_competition.NextoTeam") as factory:
            team = factory.return_value
            team.side_effect = [[Controls()], [Controls()], [Controls()], ValueError("bad action")]
            field = Arena(1, Random(9), lane="situations")
            for _ in range(2):
                field.sparring.delay = 0
                field.reset(TEACHER, [], [], dict(LEVELS, ladder=counts))
                self.assertIs(field.sparring.rival, team)
                field.length = 2
                field.act_team([Controls()])
                self.assertTrue(field.act_team([Controls()])[1])
            self.assertEqual(field.stats[f"ladder_1_{len(HOLDS)}_starts"], 1)
            self.assertEqual(field.stats["sparring_1_starts"], 1)
            self.assertEqual(field.stats["sparring_failures"], 1)
            self.assertFalse(field.stats["sparring_1_games"])

    @skipUnless(os.environ.get("NORM_TEST_NEXTO"), "Requires verified local opponent")
    def test_installed_team_matches_independent_inference_at_each_reaction(self):
        folder = os.environ["NORM_TEST_NEXTO"]
        field = Arena(3, Random(7), lane="situations")
        field.sparring.delay = 0
        field.reset(TEACHER, [], [], dict(LEVELS, sparring=folder))
        reference = NextoTeam(folder, field.sim, field.rival_slots)
        for tick in range(3 * HOLDS[0]):
            frames = [field.read(i) for i in field.rival_slots]
            if tick % HOLDS[0] == 0:
                expected = reference(frames, tick == 0)
            with patch.object(field.sim, "step_neural", wraps=field.sim.step_neural) as step:
                self.assertFalse(field.act_team([Controls()] * 3)[1])
                self.assertEqual(step.call_args.args[1-field.team::2], tuple(expected))
        self.assertFalse(field.stats["sparring_failures"])
