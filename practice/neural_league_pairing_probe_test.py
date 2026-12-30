"""CPU checks for mirrored assignments, reset calibration and paired counts."""
from itertools import permutations
from unittest import TestCase

import torch

from league_pairing_probe import FrozenPanel, HZ, KEYS, ROUNDS, SPAWNS, comparison, schedule, seats, summarize


class Kickoffs:
    """Different reset keys produce the same physical layout on each field."""
    def __init__(self, n, size):
        self.device = "cpu"
        self.n, self.c = n, size*2
        self.cars = torch.zeros(n, self.c, 19)
        spots = torch.tensor(list(permutations(SPAWNS, size)), dtype=torch.float32)
        self.layouts = torch.cat((spots, -spots), 1)

    def layout(self, keys):
        return self.layouts[(keys+torch.arange(self.n)[:, None]) % len(self.layouts)]

    def reset(self, command, keys):
        self.cars[..., 0] = self.layout(keys[:, None]).squeeze(1)


class PairedProbe(TestCase):
    def test_only_one_side_uses_champion_and_both_colors_share_the_candidate(self):
        for arms in (2, 3, 4, 11, 32):
            ours, slots = seats(arms, 4)
            bank = slots.view(-1, 2)
            self.assertTrue((bank[~ours] == 0).all())
            self.assertTrue(torch.equal(ours[::2], ~ours[1::2]))
            expected = [slot for slot in (2, 1, *range(3, arms+1)) for _ in range(8)]
            self.assertEqual(bank[ours].tolist(), expected)
        for bad in ((1, 10), (33, 10), (2, 0), (3, 65)):
            with self.assertRaises(ValueError):
                seats(*bad)

    def test_actual_layout_repeats_across_arms_and_colors_despite_field_specific_keys(self):
        for arms, size in ((3, 1), (3, 2), (3, 3), (10, 1), (11, 2)):
            pairs = 7
            f = Kickoffs(arms*2*pairs, size)
            deck, expected = schedule(f, pairs, arms, 7835)
            actual = f.layout(deck)
            torch.testing.assert_close(actual, expected)
            draws = actual.reshape(arms, pairs, 2, ROUNDS, f.c)
            torch.testing.assert_close(draws, draws[:1, :, :1].expand_as(draws))
            self.assertEqual(len(torch.unique(actual[:, 0], dim=0)), min(pairs, len(f.layouts)))

    @torch.no_grad()
    def test_grouped_inference_matches_each_frozen_export_in_both_colors(self):
        from competitive_checks import freeze
        from match_freedom import DirectLearner, INPUTS, PRESSES, _parameters
        from match_moves import STEPS, Strategy
        from match_retention import Retention
        def make(i):
            driver = DirectLearner("cpu")
            driver.strategy = Strategy("cpu")
            driver.memory = Retention()
            driver.launches = torch.zeros(len(SPAWNS), STEPS, 8).numpy()
            driver.launches[..., 0] = 1.
            driver.launches[..., 1] = i/12
            driver.model[-1].bias[0] = i/12
            driver.precision = bool(i % 2)
            return driver
        drivers = [make(i) for i in range(12)]
        exports = [freeze(m, i) for i, m in enumerate(drivers)]
        for arms, size in ((2, 1), (3, 2), (4, 2), (10, 1), (11, 2)):
            pairs = 3
            f = Kickoffs(2*pairs*arms, size)
            f.ball = torch.zeros(f.n, 9)
            who, banks = seats(arms, pairs)
            driver = FrozenPanel(f, who, banks, exports[0], exports[1:arms+1])
            x = torch.randn(f.n, f.c, INPUTS, generator=torch.Generator().manual_seed(581))
            obs, actual = driver._raw(x)
            torch.testing.assert_close(obs, x.view_as(obs))
            owner = (who*(1+torch.arange(f.n)[:, None]//(2*pairs))).flatten()
            torch.testing.assert_close(driver.launches[driver.active, 0, 0, 1], owner/12)
            self.assertTrue(torch.equal(driver.precision[driver.active], owner % 2 == 1))
            for i, source in enumerate(drivers[:arms+1]):
                for layer, saved in zip(driver.network, exports[i]["moves"][3:], strict=True):
                    torch.testing.assert_close(layer[driver.active[owner == i][0]], saved)
                selected = obs[owner == i].clone()
                if not source.precision:
                    selected[..., 113:197] = 0.
                axes, _, buttons = _parameters(source.model(selected), torch.tanh)
                expected = torch.cat((axes.clamp(-1., 1.), buttons+torch.tensor(PRESSES) >= 0.), -1)
                torch.testing.assert_close(actual[owner == i], expected)

    def test_regulation_results_count_both_color_games_but_deltas_compare_pairs(self):
        goals = torch.tensor([[1, 1, 2, 1, 0, 0], [0, 3, 1, 2, 0, 0]])
        against = torch.tensor([[1, 0, 2, 1, 2, 2], [1, 0, 2, 1, 3, 2]])
        stats = torch.zeros(2, 6, len(KEYS))
        stalls = torch.zeros_like(goals, dtype=torch.bool)
        stalls[1, 0] = True
        longest = torch.zeros_like(goals)
        longest[1, 0] = 30*HZ
        longest[1, 3] = 30*HZ-1
        base, test = comparison(stats, stats, goals, against, stalls, longest)
        self.assertEqual(base["WDL"], [1, 3, 2])
        self.assertEqual(test["WDL"], [2, 0, 4])
        self.assertEqual(test["goalsFor"], 6)
        self.assertEqual(test["goalsAgainst"], 9)
        self.assertEqual(base["pairedGoalDiffBetterEqualWorse"], [0, 3, 0])
        self.assertEqual(test["pairedGoalDiffBetterEqualWorse"], [1, 1, 1])
        self.assertEqual(test["stalledKickoffGames"], 1)
        self.assertEqual(test["gamesWithoutTouchFor30s"], 1)
        self.assertEqual(test["maxSecondsWithoutTouch"], 30.)
        self.assertIsNone(test["openPlay"]["speed"])

    def test_percentages_use_separate_car_decision_and_command_counts(self):
        matrix = torch.zeros(2, len(KEYS))
        for name, n in dict(open=100, empty=25, speed=120000, jumps=4, raw=140, rawJumps=1,
                            dryPresses=12, dryCommands=48, edges=2, touches=12).items():
            matrix[:, KEYS.index(name)] = n
        report = summarize(matrix)
        self.assertEqual(report["speed"], 1200)
        self.assertEqual(report["touches"], 24)
        self.assertEqual(report["jumpEdges"], 4)
        self.assertEqual(report["emptyPct"], 25)
        self.assertEqual(report["dryPressPct"], 25)
        self.assertEqual(report["jumpPct"], 2)
        self.assertAlmostEqual(report["rawJumpPct"], .714)
