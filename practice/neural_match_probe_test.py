from collections import Counter
from dataclasses import replace
from math import pi
from unittest import TestCase
from unittest.mock import patch

import torch

from arena import Car, Controls, Frame
from neural_match_probe import _Side, benchmark
from neural_model import Agent


class MatchProbeTests(TestCase):
    def test_paired_starts_and_fresh_histories(self):
        starts = [[], []]

        def team(player):
            def create():
                first = True

                def step(frames, reset):
                    nonlocal first
                    if first:
                        self.assertTrue(reset)
                        self.assertEqual(frames[0].time, 0.)
                        starts[player].append([(f.me.team, f.me.pos, f.me.vel, f.ball, f.velocity) for f in frames])
                        first = False
                    return [Controls()] * len(frames)
                return step
            return create

        row, = benchmark(team(0), team(1), sizes=(3,), pairs=4, seconds=1)
        self.assertEqual(row["games"], 8)
        self.assertEqual(row["pairDraws"], 4)
        self.assertEqual(row["candidate"], row["opponent"])
        self.assertEqual(len(starts[0]), 8)
        for index, start in enumerate(starts[0]):
            self.assertEqual(start[0][0], index % 2)
            self.assertEqual(start, starts[1][index ^ 1])

    def test_score_always_belongs_to_the_candidate_even_after_swapping_teams(self):
        scores = [(3, 0), (1, 2), (0, 1), (0, 0), (0, 2), (0, 2)]
        with patch("neural_match_probe._match", side_effect=scores):
            row, = benchmark(object, object, sizes=(2,), pairs=3, seconds=5)
        self.assertEqual((row["goalsFor"], row["goalsAgainst"]), (7, 4))
        self.assertEqual((row["wins"], row["draws"], row["losses"]), (3, 1, 2))
        self.assertEqual((row["pairWins"], row["pairDraws"], row["pairLosses"]), (1, 1, 1))

    def test_short_trial_with_a_full_clock_preserves_duration_and_remaining_time(self):
        histories = []

        def create():
            times = []
            histories.append(times)

            def step(frames, reset):
                times.append(frames[0].remaining)
                return [Controls()]
            return step

        benchmark(create, create, sizes=(1,), pairs=1, seconds=2, clock=300)
        self.assertEqual(len(histories), 4)
        for values in histories:
            self.assertEqual(values, [(300*60 - 4*t)/60 for t in range(30)])
        with self.assertRaises(ValueError):
            benchmark(create, create, seconds=3, clock=2)

    def test_useful_touches_require_unambiguous_contact_and_impulse(self):
        counts = Counter()
        team = _Side(None, counts)
        car = Car(1, 1, (0, -2300, 345), (0, -970, 0), -pi/2, 40, grounded=False)
        frame = Frame(0., car, (), (0, -2500, 345), (0, 0, 0))
        shot = replace(frame, velocity=(0, -2300, 0))
        team.observe(frame, shot, 4, False)
        self.assertEqual(counts["touches"], 0)
        team.observe(shot, shot, 4, True)
        self.assertEqual(counts["useful"], 0)
        team.observe(frame, shot, 4, True)
        self.assertEqual((counts["touches"], counts["highTouches"], counts["useful"], counts["shots"]), (2, 2, 1, 1))

    def test_model_and_rng_unchanged_by_cpu_probe(self):
        model = Agent().train()
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state()
        row, = benchmark(model, weights, sizes=(1,), pairs=1, seconds=1)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertTrue(all(torch.equal(weights[k], v) for k, v in model.state_dict().items()))
        self.assertEqual(row["candidate"], row["opponent"])
