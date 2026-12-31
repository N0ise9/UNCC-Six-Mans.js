"""Full-game trend rows survive restarts and never count practice fragments."""
from copy import deepcopy
from unittest import TestCase

from match_competition import Competition, HISTORY, _record_game, _record_trend
from tests.match.test_match_competition import Fields, data, trainer


class DetailedFields(Fields):
    def submit(self, slot, start, actor):
        job = super().submit(slot, start, actor)
        game = job.result()
        game["counts"]["shots"] = 1
        if game["complete"]:
            game["finalStats"] = dict(openTouches=12+slot, shots=4, saves=0, pressureWins=3,
                                      ownGoalTouches=0, kickoffWins=1, kickoffAttempts=4,
                                      shotGoals=1, trackedShots=3)
            if slot >= self.lanes:
                game["finalStats"].update(ourPossessions=12, theirPossessions=9)
        return job


class MatchTrends(TestCase):
    def test_generation_is_final_update_and_lanes_keep_their_own_complete_totals(self):
        league = Competition(trainer(), DetailedFields(), 100)
        for generation in (101, 102, 103):
            league.start(None, object(), generation, True, lambda: None)
            league.finish(self.fail, lambda: None)
            for name in ("assisted", "autonomous"):
                self.assertEqual(len(league.report[name]["trends"]["games"]), 0 if generation == 101 else 2)
        saved = deepcopy(league.player.report)
        resumed = Competition(trainer(saved), DetailedFields(), 103)
        for name, slot, possession in (("assisted", 0, [None, None]), ("autonomous", 2, [12, 9])):
            trends = resumed.report[name]["trends"]
            self.assertEqual(trends["started"], 100)
            self.assertEqual(trends["games"], [
                [102, 1, "Nexto", 2, 1, 12+slot, 4, 0, 3, 0, *possession, 1, 4, 1, 3],
                [102, 2, "self", 2, 1, 13+slot, 4, 0, 3, 0, *possession, 1, 4, 1, 3],
            ])
            self.assertEqual(resumed.report[name]["liveGames"], [])
        for generation in (104, 105):
            resumed.start(None, object(), generation, True, lambda: None)
            resumed.finish(self.fail, lambda: None)
        rows = resumed.report["autonomous"]["trends"]["games"]
        self.assertEqual([item[:5] for item in rows[2:]],
                         [[105, 3, "protected", 2, 1], [105, 1, "standard", 1, 2]])

    def test_legacy_scores_stay_separate_from_dated_games(self):
        old = Competition(trainer(), Fields(), 40)
        row = old.report["autonomous"]
        del row["trends"]
        game = data(2, 1, "Nexto", 2250, True)
        for _ in range(19):
            _record_game(row, game)
        resumed = Competition(trainer(deepcopy(old.player.report)), Fields(), 60)
        row = resumed.report["autonomous"]
        trends = row["trends"]
        self.assertEqual(trends["games"], [])
        self.assertEqual(trends["windows"], [[60, 19, [(1, 2)]*19]])
        game["score"] = (0, 3)
        _record_game(row, game)
        _record_trend(row, game, 61)
        self.assertEqual(trends["games"], [[61, 2, "Nexto", 3, 0]+[None]*11])
        self.assertEqual(trends["windows"][-1], [61, 20, [(1, 2)]*19+[(3, 0)]])
        again = Competition(trainer(deepcopy(resumed.player.report)), Fields(), 61)
        self.assertEqual(again.report["autonomous"]["trends"], trends)

    def test_eviction_keeps_newest_games_and_whole_windows_without_losing_totals(self):
        row = Competition(trainer(), Fields(), 0).report["assisted"]
        game = data(3, 0, "Nexto", 2250, True)
        for generation in range(1, 1302):
            game["score"] = (generation % 4, 2)
            _record_game(row, game)
            _record_trend(row, game, generation)
        trends = row["trends"]
        self.assertEqual(row["games"], 1301)
        self.assertEqual(len(trends["games"]), HISTORY)
        self.assertEqual(trends["games"][0][0], 1302-HISTORY)
        self.assertEqual(trends["games"][-1][0], 1301)
        self.assertEqual([ordinal for _, ordinal, _ in trends["windows"]], list(range(40, 1301, 20)))
        self.assertEqual(trends["windows"][-1][2], [(g % 4, 2) for g in range(1281, 1301)])
