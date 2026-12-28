"""Attack attribution and paired rollout checks without a private checkpoint."""
from math import pi
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arena import Car, Controls, Frame
import match_attack_probe as probe
from simulation import rs


def frames(y, vy=0., hits=(), scores=(0, 0)):
    cars = [Car(i, i % 2, (2500., 0., 17.), (0., 0., 0.), 0., 30.) for i in range(4)]
    return [Frame(0., car, tuple(c for c in cars if c != car), (0., y, 93.), (0., vy, 0.),
                  scores=scores, touched=car.id in hits) for car in cars]


class Idle:
    def __init__(self, *args):
        self.seats = (SimpleNamespace(key="power_shot"),)

    def __call__(self, rows, reset):
        return [Controls() for _ in rows]

    def correct(self, rows, side, commands):
        pass


class Tests(unittest.TestCase):
    def test_reproducible_batches_do_not_change_when_filtered(self):
        all_cases = probe.scenarios(rounds=2)
        subset = probe.scenarios(rounds=2, sizes=(2, 3), only="contested")
        self.assertEqual(subset, tuple(c for c in all_cases if c.size > 1 and c.group == "contested"))
        self.assertEqual(len(set(subset)), 16)
        for blue, orange in zip(all_cases[::2], all_cases[1::2]):
            self.assertEqual((blue.side, orange.side), (0, 1))
            self.assertEqual((blue.seed, blue.start, blue.size), (orange.seed, orange.start, orange.size))
        with self.assertRaises(ValueError):
            probe.scenarios(seconds=0)

    def test_distinct_touches_chains_losses_and_timeouts(self):
        stats = probe.Attacks(0)
        before = frames(450.)
        for tick, (y, hits) in enumerate(((550, (0,)), (650, (0,)), (750, (2,)), (850, (0,)),
                                          (950, (1,)), (900, (2,)), (700, (0, 1)), (200, (0,)),
                                          (-50, ()), (30, (0,)))):
            after = frames(y, hits=hits)
            stats.step(before, after, ("pathing", "pathing"), tick)
            before = after
        counts = stats.finish((0, 0))
        self.assertEqual(counts["touches"], 8)
        self.assertEqual(counts["attackTouches"], 6)
        self.assertEqual(counts["attacks"], 4)
        for k in ("firstTouches", "continuedAttacks", "threeTouchAttacks", "opponentNext",
                  "contestedEnds", "retreats", "unresolved", "draws"):
            self.assertEqual(counts[k], 1, k)
        self.assertEqual(counts["giveaways"], 0)
        self.assertEqual(counts["shots"], 0)

    def test_shot_selection_or_a_deflected_flight_earns_nothing(self):
        stats = probe.Attacks(1)
        hit = frames(-2400, -1800, (1,))
        keys = ("power_shot", "ground_shooting")
        stats.step(frames(-2350), hit, keys, 0)
        self.assertFalse(stats.counts["shots"])
        stats.step(hit, frames(-2450, 500, (0,)), keys, 1)
        self.assertFalse(stats.counts["shots"])
        self.assertEqual(stats.counts["opponentNext"], 1)
        self.assertEqual(stats.counts["opponentAfterOne"], 1)

    def test_teammate_followup_goal_requires_two_distinct_hits(self):
        for slot in (0, 2):
            stats = probe.Attacks(0)
            keys = ("pathing", "pass_play")
            hit = frames(4900, 300, (0,))
            stats.step(frames(4870), hit, keys, 0)
            stats.step(hit, frames(5230, 1200, (slot,), (1, 0)), keys, 1)
            self.assertEqual(stats.counts["attackGoals"], 1)
            self.assertEqual(stats.counts["multiTouchGoals"], int(slot == 2))

    def test_real_goal_ends_window_and_is_a_single_verified_shot(self):
        def setup(sim, _):
            sim.reset("attack")
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0., 3100., 93.)))
            sim._cars[0].set_state(rs.CarState(pos=rs.Vec(0., 2940., 17.),
                vel=rs.Vec(0., 1550., 0.), rot_mat=rs.Angle(yaw=pi/2).as_rot_mat()))
            sim._cars[1].set_state(rs.CarState(pos=rs.Vec(3000., 0., 17.)))
            sim._observe()
        cases = (probe.Case(1, 0, 99, "attack", 5), probe.Case(1, 1, 99, "attack", 5))
        with patch.object(probe, "NextoTeam", Idle), patch.object(probe, "reset", setup):
            results = probe.evaluate(cases, (), Idle)
        self.assertTrue(all(c["ticks"] < 5*probe.MOTOR_HZ for _, c in results))
        self.assertEqual(results[1][1]["shots"], 0)
        totals = probe.summarize(results)["all"]
        for key in ("wins", "losses", "goalsFor", "goalsAgainst", "attackGoals", "shots", "attacks"):
            self.assertEqual(totals[key], 1, key)
        self.assertEqual(totals["windows"], 2)

    def test_baseline_restored_even_if_evaluation_fails(self):
        import match_rollout
        source = object.__new__(probe._Archive)
        source.files = {"match_rollout": b"class MatchTeam: pass"}
        with patch.object(probe, "_Archive", return_value=source), self.assertRaisesRegex(RuntimeError, "interrupted"):
            with probe.baseline_team() as original:
                self.assertIsNot(original, probe.MatchTeam)
                raise RuntimeError("interrupted")
        import match_rollout as restored
        self.assertIs(restored, match_rollout)

    def test_paired_benchmark_snapshots_weights_and_cases_once(self):
        weights = (np.ones(2),)
        batch = probe.scenarios(sizes=(2,), only="contested")
        with patch.object(probe, "baseline_team", return_value=nullcontext(Idle)), \
                patch.object(probe, "load", return_value=(11, weights)) as load, \
                patch.object(probe, "evaluate", return_value=[]) as evaluate:
            result = probe.benchmark(iter(batch), baseline=True)
        self.assertEqual(result["generation"], 11)
        load.assert_called_once()
        self.assertEqual(evaluate.call_count, 2)
        for call in evaluate.call_args_list:
            self.assertEqual(call.args[0], batch)
            self.assertIs(call.args[1], weights)
            self.assertFalse(weights[0].flags.writeable)


if __name__ == "__main__":
    unittest.main()
