"""Training matchmaking uses completed games and keeps a diverse rotation."""
from collections import Counter
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Car, Controls, Frame
import neural_league as league


POOL = ("recent", "archive", "champion")


class LeagueTests(TestCase):
    def test_short_goals_cannot_mask_losses_in_full_matches(self):
        counts = Counter(league_3_aggressive_wins=6, league_3_aggressive=3000)
        fresh = league.levels(counts)
        full = league.key(3, "aggressive", match=True)
        self.assertEqual(fresh[full], .5)
        stats = Counter()
        for _ in range(70):
            league.record(stats, 3, "aggressive", 1)
        for _ in range(20):
            league.record(stats, 3, "aggressive", -2, match=True)
        league.adapt(counts, stats)
        counts.update(stats)
        levels = league.levels(counts)
        self.assertGreater(levels[full], .9)
        self.assertLess(levels[league.key(3, "aggressive")], .01)
        self.assertEqual(league.report(counts), [
            dict(size=3, style="aggressive", wins=76, losses=20, draws=0)])
        # Vulnerability in full games also increases the share of short
        # practice against this opponent independent of the short results.
        for match in (True, False):
            before = league._weights(3, POOL, levels | {full: .5}, match)
            after = league._weights(3, POOL, levels, match)
            self.assertGreater(after["aggressive"], before["aggressive"])
            self.assertEqual(league._weights(2, POOL, levels, match),
                             league._weights(2, POOL, fresh, match))
        full_weight = league._weights(3, POOL, levels, True)
        levels[league.key(3, "aggressive")] = 1.
        self.assertEqual(full_weight, league._weights(3, POOL, levels, True))
        self.assertEqual(levels[league.key(3, "champion", match=True)], .5)

    def test_stronger_play_unlocks_more_self_play_with_both_pressure_types_retained(self):
        stats, counts = Counter(), Counter()
        for _ in range(70):
            for name in (*league.STYLES, "mixed", "archive"):
                league.record(stats, 3, name, 1, match=True)
            league.record(stats, 3, "champion", -1, match=True)
            league.record(stats, 3, "recent", 0, match=True)
        league.adapt(counts, stats)
        weights = league._weights(3, POOL, league.levels(counts), True)
        self.assertAlmostEqual(sum(weights.values()), 1.)
        self.assertGreater(sum(weights[name] for name in POOL), .58)
        self.assertGreater(weights["champion"], weights["recent"])
        self.assertGreater(weights["recent"], weights["archive"])
        self.assertGreater(weights["aggressive"], .10)
        self.assertGreater(weights["mixed"], .06)
        self.assertGreater(min(weights.values()), 0.)
        # No snapshots at startup and no mixed teams in duels.
        duel = league._weights(1, (), {}, True)
        self.assertEqual(set(duel), set(league.STYLES))
        self.assertAlmostEqual(sum(duel.values()), 1.)

    def test_extra_snapshots_do_not_displace_other_groups(self):
        rng = Random(713)
        labels = ("recent", "recent", "archive", "champion")
        picks = Counter(league.select(rng, 3, labels, {}, match=True) for _ in range(5000))
        self.assertGreater(picks["recent", 0], 300)
        self.assertGreater(picks["recent", 1], 300)
        self.assertGreater(picks["archive", 2], 680)
        self.assertGreater(picks["champion", 3], 680)
        self.assertTrue(all(labels[i] == name for name, i in picks if i is not None))

    def test_neural_pair_shares_one_reset_and_keeps_per_car_controls(self):
        rng = Random(300)
        calls = []

        def script(name):
            return lambda frames, reset: [Controls() for _ in frames]

        def neural(frames, reset):
            calls.append(([frame.me.id for frame in frames], reset))
            return [Controls(steer=frame.me.id / 3) for frame in frames]

        cars = [Car(i, 0, (0., i * 950., 17.), (0., 0., 0.), 0., 40.) for i in (1, 2, 3)]
        frames = [Frame(0., c, tuple(p for p in cars if p != c), (0., 0., 93.), (0., 0., 0.))
                  for c in cars]
        teams = [league.MixedTeam(rng, 3, script, [lambda: neural]) for _ in range(30)]
        self.assertEqual({2, 3}, {len(team.groups) for team in teams})
        paired = next(team for team in teams if len(team.groups) == 2)
        with patch.object(league, "disrupt", return_value=Controls(boost=True)):
            for reset in (True, False, True):
                actions = paired(frames, reset)
                self.assertEqual(actions[paired.runner], Controls(boost=True))
                for i in range(3):
                    if i != paired.runner:
                        self.assertEqual(actions[i], Controls(steer=cars[i].id / 3))
        self.assertEqual([reset for _, reset in calls], [True, False, True])
        self.assertTrue(all(set(ids) == {1, 2, 3} - {cars[paired.runner].id} for ids, _ in calls))
        with self.assertRaises(ValueError):
            paired(frames[:2], True)
