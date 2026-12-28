"""Offline pressure practice, from scheduling to the learner and report."""
from collections import deque
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arena import Controls
from match_context import Context
import match_learn as learn
from match_policy import N, WIDTH
import match_rehearsal as rehearsal
from match_rollout import Opponent, play
from match_train import Training, approval_trials
from simulation import Simulation


class PressurePractice(unittest.TestCase):
    def test_select_a_contestable_race_and_count_each_outcome_once_per_role(self):
        def scene(eta):
            return rehearsal.Situation(0, (), None, (), eta)
        early, close, late = scene(.1), scene(1.), scene(3.)
        self.assertIs(rehearsal.select_duel([early, close, late], Random(1)), close)
        self.assertIs(rehearsal.select_duel([late], Random(1)), late)
        stats = rehearsal.pressure_stats()
        rehearsal.record_pair(stats, [])
        rehearsal.record_pair(stats, [dict(counts=dict(openTouches=3, shots=2, saves=1, goalsAgainst=1)),
                                      dict(counts=dict(shots=1, goalsFor=1, saves=3))])
        self.assertEqual(stats, dict(pairs=1, attackTouches=1, attackShots=1, attackGoals=0,
                                     defenseTouches=0, defenseSaves=1, conceded=0))

    def test_paired_physics_is_practice_only_and_never_becomes_another_teacher(self):
        sim = Simulation(84, 1)
        sim.reset("midfield")
        scene = rehearsal.Situation(1, tuple((c.id, c.get_state()) for c in sim._cars),
                                    sim._arena.ball.get_state(),
                                    tuple(p.get_state() for p in sim._arena.get_boost_pads()))
        bank = deque([scene])
        weights = learn.export(learn.frozen(learn.network()))
        jobs = rehearsal.pressure_pair(Path(), weights, 1, 12, bank)
        self.assertEqual(rehearsal.pressure_pair(Path(), weights, 1, 13, bank), [])
        self.assertEqual([j[4] for j in jobs], [1, 0])
        self.assertNotEqual(jobs[0][6], jobs[1][6])
        # Exercise the real RocketSim restore and both seat trajectories
        # without an installed Academy, opponent model or process pool.
        with patch("match_skills.Skills") as skills, patch("match_rollout.Demonstrations") as observer, \
                patch("match_opponents.opponent", return_value=Opponent("rush")):
            motor = skills.return_value
            motor.sequence = motor.leap = None
            motor.observe.side_effect = lambda f: Context().observe(f)
            motor.act.return_value = motor.refine.return_value = Controls(throttle=1.)
            for job in jobs:
                self.assertIs(job[5], scene)
                self.assertEqual((job[2], job[7], job[8]), ("Nexto", 4, True))
                result = play(*job)
                self.assertTrue(result["trajectories"][0])
                self.assertNotIn("demonstrations", result)
                self.assertNotIn("situations", result)
                with self.assertRaises(ValueError):
                    play(*job[:-1], False)
                with self.assertRaises(ValueError):
                    play(*job[:2], "Nexto delay 6", *job[3:])
            observer.assert_not_called()

    def test_step_trains_on_both_roles_without_inflating_regular_games_or_difficulty(self):
        # Start in 2v2 with one ordinary rehearsal and one earlier Nexto
        # attack. The regular game contributes a new scene for a later update.
        older = rehearsal.Situation(1, (), None, (), 1.)
        new = rehearsal.Situation(0, (), None, (), 1.)
        state = np.zeros(WIDTH, np.float32)
        bias = np.zeros(N, np.float32)
        row = [state, bias, 0, -np.log(N), 0., .01, 1]
        seats = []

        def simulate(_, jobs):
            seats.clear()
            results = []
            for job in jobs:
                short = isinstance(job[5], rehearsal.Situation)
                paths = [[row]*(2 if short else 16) for _ in range(job[3])]
                seats.append(paths)
                counts = dict(games=1, decisions=sum(map(len, paths)), fieldDecisions=1)
                game = dict(counts=counts, skills={}, trajectories=paths)
                if short and job[2] == "Nexto":
                    counts.update(openTouches=3, shots=1, goalsFor=1, saves=2, goalsAgainst=1)
                elif job[2] == "Nexto":
                    game.update(demonstrations=[], situations=[new])
                results.append(game)
            return results

        with TemporaryDirectory() as folder, patch("academy_workers.require_capacity"), \
                patch("match_skills.Skills") as skills, \
                patch("neural_sparring.available", return_value=True), \
                patch("match_train.batch", side_effect=simulate) as batch, \
                patch("match_learn.update", wraps=learn.update) as update:
            home = Path(folder)
            (home/"match").mkdir()
            skills.validate.return_value = dict(count=84, run=1, generation=84)
            trainer = Training(home, 12, cpu=True)
            trainer.open()
            r = trainer.report
            r.update(stage=7, generation=1, stageUpdates=32)
            trainer.situations[2].append(older)
            trainer.pressure_scenes[2].append(older)
            trainer.step(None)
            jobs = batch.call_args.args[1]
            self.assertEqual(len(jobs), 15)
            self.assertEqual([job[4] for job in jobs[-2:]], [1, 0])
            self.assertTrue(all(job[5] is older for job in jobs[-2:]))
            self.assertEqual(len({job[6] for job in jobs}), 15)
            self.assertEqual(list(trainer.pressure_scenes[2]), [new])
            self.assertEqual(list(trainer.situations[2]), [new])
            self.assertEqual(r["demonstrations"]["games"], 1)
            self.assertEqual(r["rehearsal"]["attempts"], 1)
            self.assertEqual(r["pressurePractice"], dict(pairs=1, attackTouches=1, attackShots=1,
                             attackGoals=1, defenseTouches=1, defenseSaves=1, conceded=1))
            self.assertEqual((r["ladder"]["games"], r["ladder"]["fullGames"]), (1, 1))
            for counts in (r["training"], r["totals"]):
                self.assertEqual((counts["games"], counts["decisions"]), (12, 384))
            self.assertEqual((r["history"][-1]["goalsFor"], r["history"][-1]["goalsAgainst"]), (0, 0))
            self.assertEqual(r["training"]["shots"], 0)
            self.assertEqual(len(trainer.recent), 12)
            self.assertEqual(r["benchmarks"], [])
            pressure = update.call_args.kwargs["pressure_paths"]
            self.assertEqual(list(map(id, pressure)), list(map(id, seats[0]+seats[-2]+seats[-1])))
            self.assertEqual(r["optimizer"]["pressureDecisions"], 40)
            self.assertTrue(r["optimizer"]["pressureNative"])
            self.assertEqual(r["optimizer"]["pressureShare"], .2)
            snapshot = json.loads((home/"match"/"status.json").read_text(encoding="utf-8"))
            self.assertEqual(snapshot["pressurePractice"], r["pressurePractice"])
            self.assertEqual(snapshot["optimizer"], r["optimizer"])
            exams = approval_trials(home, (), "Nexto", r, 45, 0, "testTurns")
            self.assertTrue(all(not job[8] and isinstance(job[5], str) for job in exams))
            self.assertTrue({job[6] for job in jobs}.isdisjoint(job[6] for job in exams))

            # Generation 3 uses delayed Nexto. Consume the ordinary attempt
            # but preserve the full-speed scene for a future native field.
            trainer.step(None)
            self.assertEqual(len(batch.call_args.args[1]), 13)
            self.assertFalse(r["optimizer"]["pressureNative"])
            self.assertEqual(r["optimizer"]["pressureDecisions"], 32)
            self.assertEqual(r["optimizer"]["pressureShare"], .13)
            self.assertEqual(list(trainer.pressure_scenes[2]), [new])
            self.assertEqual(r["pressurePractice"]["pairs"], 1)
            self.assertEqual(r["demonstrations"]["games"], 1)

            # A full-speed game at stage 6 neither consumes nor creates duels.
            r.update(stage=6, generation=4, stageUpdates=0)
            trainer.pressure_scenes[3].append(older)
            trainer.step(None)
            self.assertEqual(batch.call_args.args[1][0][2], "Nexto")
            self.assertEqual(len(batch.call_args.args[1]), 12)
            self.assertEqual(list(trainer.pressure_scenes[3]), [older])
            self.assertEqual(r["pressurePractice"]["pairs"], 1)
            resumed = Training(home, 12, cpu=True)
            resumed.open()
            self.assertEqual(resumed.report["pressurePractice"], r["pressurePractice"])
            self.assertFalse(any(resumed.pressure_scenes.values()))
