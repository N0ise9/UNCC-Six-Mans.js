from dataclasses import replace
from itertools import combinations
from math import dist
import os
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from arena import Car, Controls, Frame
from neural_defense_probe import _start, _trial, benchmark
from neural_model import Agent


def idle():
    return lambda frames, reset: [Controls()] * len(frames)


class DefenseProbeTests(TestCase):
    def test_starts_rotate_all_players_and_ball_with_the_defending_team(self):
        for size in (2, 3):
            for wide in (False, True):
                sims = [_start(size, "test-attack", side, wide) for side in (0, 1)]
                for i in range(2*size):
                    a, b = sims[0].frame(i), sims[1].frame(i ^ 1)
                    self.assertFalse(a.kickoff)
                    self.assertEqual(a.me.team, 1-b.me.team)
                    self.assertEqual(a.me.boost, b.me.boost)
                    for p, q in ((a.ball, b.ball), (a.velocity, b.velocity),
                                 (a.me.pos, b.me.pos), (a.me.vel, b.me.vel)):
                        self.assertLess(dist(p, (-q[0], -q[1], q[2])), .01)
                cars = [f.me.pos for f in sims[0]._frames]
                self.assertGreater(min(dist(a, b) for a, b in combinations(cars, 2)), 300)
                self.assertEqual(min(range(len(cars)), key=lambda i: dist(cars[i], a.ball)), 1)

    def test_saves_require_an_on_net_attack_sole_clearance_and_safe_follow_through(self):
        car = Car(0, 0, (0, 2300, 17), (0, 750, 0), 0, 60)
        start = Frame(0, car, (), (0, 2900, 93), (0, 380, 0))
        shot = replace(start, velocity=(0, 2000, 0))
        block = replace(start, velocity=(0, -1000, 0))

        def trial(incoming=shot, outgoing=block, simultaneous=False, rebound=False, length=8):
            def frames():
                yield start
                yield incoming
                yield outgoing
                for _ in range(length):
                    yield outgoing
            sequence = frames()
            field = SimpleNamespace(neural_frame=lambda _: next(sequence))
            steps = [(4, False, hits) for hits in ([1, 0, 0, 0], [simultaneous, 1, 0, 0],
                                                   [rebound, 0, 0, 0], *([[0]*4]*(length-1)))]
            with patch("neural_defense_probe.NextoTeam"), patch("neural_defense_probe._play", return_value=steps):
                return _trial(field, 2, 1, idle(), ".")

        saved = trial()
        self.assertEqual((saved["shotsAgainst"], saved["saves"]), (1, 1))
        self.assertEqual(trial(incoming=replace(shot, velocity=(2100, 1800, 0)))["saves"], 0)
        self.assertEqual(trial(outgoing=replace(shot, velocity=(0, 1200, 0)))["saves"], 0)
        self.assertEqual(trial(simultaneous=True)["saves"], 0)
        self.assertEqual(trial(rebound=True)["saves"], 0)
        self.assertEqual(trial(length=7)["saves"], 0)

    def test_fresh_histories_regulation_clock_and_swapped_attackers(self):
        histories = []

        def make():
            history = []
            histories.append(history)

            def play(frames, reset):
                history.append((reset, frames[0].remaining, frames[0].me.team))
                return idle()(frames, reset)
            return play

        with patch("neural_defense_probe.NextoTeam", return_value=idle()) as team:
            row, = benchmark(make, pairs=1, sizes=(2,))
        self.assertEqual(row["games"], 2)
        self.assertEqual([list(c.args[2]) for c in team.call_args_list], [[1, 3], [0, 2]])
        self.assertEqual(len(histories), 2)
        for side, history in enumerate(histories):
            self.assertEqual(history[0], (True, 180., side))
            self.assertTrue(all(not reset for reset, *_ in history[1:]))
            self.assertLessEqual(len(history), 90)

    def test_invalid_panel_is_rejected_before_loading_an_opponent(self):
        for bad in (dict(sizes=[]), dict(sizes=(1,)), dict(pairs=0), dict(pairs=True), dict(seed=.1)):
            with self.assertRaises(ValueError):
                benchmark(idle, **bad)

    @skipUnless(os.environ.get("NORM_TEST_NEXTO"), "Requires verified local opponent")
    def test_real_opponent_attacks_and_scores_without_modifying_the_candidate(self):
        opts = dict(pairs=2, seed=19883, nexto=os.environ["NORM_TEST_NEXTO"])
        rows = benchmark(idle, **opts)
        self.assertTrue(all(r["attackFirst"] == r["games"] for r in rows))
        self.assertTrue(all(r["goalsAgainst"] and r["shotsAgainst"] for r in rows))
        for r in rows:
            self.assertEqual(r["goalsAgainst"], r["outcomes"].count("A"))
            self.assertEqual(r["goalsFor"], r["outcomes"].count("F"))
        model = Agent().train()
        weights = {k: v.clone() for k, v in model.state_dict().items()}
        rng = torch.get_rng_state()
        self.assertEqual(benchmark(model, **opts), benchmark(weights, **opts))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(model.training)
        self.assertTrue(all(torch.equal(weights[k], v) for k, v in model.state_dict().items()))
