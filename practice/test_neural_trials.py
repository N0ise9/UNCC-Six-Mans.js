from dataclasses import replace
from itertools import combinations
from math import dist, hypot
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Controls
from controller import Controller
from neural_trials import (MIN_SEEDS, MIN_SKILL_TRIALS, SKILLS, play_match, play_pair,
                           promotion_gate, reset_skill, run_skill, skill_success)
from simulation import Simulation


def idle(frames, reset):
    return [Controls()] * len(frames)


class MechanicsTests(TestCase):
    def test_all_starts_are_playable_from_every_slot(self):
        for size in (1, 2, 3):
            sim = Simulation(12, size)
            for slot in range(2 * size):
                for difficulty in (0, 1):
                    for skill in SKILLS:
                        reset_skill(sim, size, slot, skill, Random(slot), difficulty)
                        start = sim.frame(slot)
                        positions = [start.ball, start.me.pos, *(c.pos for c in start.others)]
                        self.assertTrue(all(dist(a, b) > 200 for a, b in combinations(positions, 2)))
                        self.assertEqual(start.time, 0)
                        self.assertEqual(start.me.team, slot % 2)
                        self.assertEqual(start.kickoff, skill == "kickoff")
                        if skill == "kickoff":
                            self.assertTrue(all(hypot(*start.me.pos[:2]) <= hypot(*c.pos[:2])
                                                for c in start.others if c.team == start.me.team))
                        elif skill == "defense":
                            self.assertLess(start.velocity[1] * start.me.direction, -1000)
                        elif skill == "aerial":
                            self.assertGreater(start.ball[2], 400)
                            self.assertEqual(start.me.grounded, bool(difficulty))
                        elif skill == "recovery":
                            self.assertFalse(start.me.grounded)
                        self.assertFalse(sim.step(*[Controls()] * (size * 2)))
                        if skill == "wall":
                            self.assertTrue(sim.frame(slot).me.grounded)
                            self.assertGreater(abs(start.me.pos[0]), 4000)
        for args in ((2, 0, "wall", 0), (3, 6, "wall", .3), (3, 2, "unknown", 1), (3, 1, "ground", 1.2)):
            with self.assertRaises(ValueError):
                reset_skill(sim, *args[:3], Random(1), args[3])

    def test_success_is_a_controlled_landing_or_specific_personal_touch(self):
        sim = Simulation(12)
        sim.reset("midfield")
        for slot in (0, 1):
            f = sim.frame(slot)
            car = replace(f.me, pos=(0, 0, 17), vel=(750, 0, 0), yaw=0)
            shot = replace(f, me=car, ball=(0, 0, 95), velocity=(0, car.direction * 1500, 0), time=1)
            for skill in ("ground", "defense", "kickoff"):
                self.assertTrue(skill_success(skill, f, shot, True))
                self.assertFalse(skill_success(skill, f, shot, False))
                self.assertFalse(skill_success(skill, f, replace(shot, velocity=(0, 0, 0)), True))
            self.assertTrue(skill_success("recovery", f, shot, False))
            self.assertFalse(skill_success("recovery", f, replace(shot, time=4), False))
            high = replace(shot, ball=(0, 500, 520), me=replace(car, pos=(0, 400, 500), grounded=False))
            wall = replace(high, ball=(3970, 500, 520), me=replace(car, pos=(4079, 400, 500)))
            for skill, success in (("aerial", high), ("wall", wall)):
                self.assertTrue(skill_success(skill, f, success, True))
                self.assertFalse(skill_success(skill, f, shot, True))
                self.assertFalse(skill_success(skill, f, success, False))

    def test_held_out_run_uses_requested_team_and_neural_state(self):
        controller = Controller()

        def learner(frames, reset):
            self.assertEqual([f.me.team for f in frames], [1, 1])
            if reset:
                self.assertEqual(frames[0].remaining, 5)
                self.assertTrue(frames[0].pads)
            return [Controls(), controller.drive(frames[1], "challenge")]

        self.assertTrue(run_skill(2, 14, 3, "kickoff", learner, idle))


class MatchTests(TestCase):
    def test_regulation_15hz_clock_and_sudden_death_cap(self):
        observed = []

        def team(frames, reset):
            f = frames[0]
            observed.append((f.time, f.remaining, reset))
            return idle(frames, reset)

        self.assertEqual(play_match(1, 7, team, idle), (0, 0))
        self.assertEqual(len(observed), 360 * 15)
        self.assertEqual(observed[0], (0, 300, True))
        self.assertEqual(observed[1], (1 / 15, 300 - 1 / 15, False))
        self.assertEqual(observed[300 * 15], (300, 0, True))
        self.assertEqual(observed[-1], (360 - 1 / 15, 0, False))

    def test_replay_goal_resets_controls_and_preserves_score_and_clock(self):
        scene = {"source": "pro", "ball": [0, 4880, 98], "ballVelocity": [0, 2000, 0],
                 "ballSpin": [1, 0, 0], "cars": [
                     {"p": [1000, y, 17], "v": [0, 0, 0], "q": [0, 0, 0, 1],
                      "omega": [0, 0, 0], "boost": 0} for y in (-3000, 3000)]}
        starts = []

        def team(frames, reset):
            if reset:
                starts.append(frames[0])
            return idle(frames, reset)

        self.assertEqual(play_match(1, 15, idle, team, scene=scene, seconds=1), (1, 0))
        first, restart = starts
        self.assertFalse(first.kickoff)
        self.assertEqual(first.spin, (1, 0, 0))
        self.assertEqual(restart.scores, (1, 0))
        self.assertEqual(restart.remaining, 1 - restart.time)
        self.assertGreater(restart.time, 0)
        self.assertTrue(restart.kickoff)

    def test_abort_and_policy_contract(self):
        with self.assertRaises(InterruptedError):
            play_match(1, 17, idle, idle, stop=iter([False, False, True]).__next__)
        with self.assertRaises(InterruptedError):
            run_skill(1, 17, 0, "kickoff", idle, idle, stop=lambda: True)
        with self.assertRaises(ValueError):
            play_match(2, 14, lambda frames, reset: [Controls()], idle)

    def test_paired_games_swap_sides_with_same_seed(self):
        with patch("neural_trials.play_match", side_effect=[(4, 2), (1, 0)]) as play:
            rival = lambda frames, reset: idle(frames, reset)
            self.assertEqual(play_pair(2, 33, idle, rival), (2, -1))
        self.assertEqual([call.args for call in play.call_args_list],
                         [(2, 33, idle, rival), (2, 33, rival, idle)])


class GateTests(TestCase):
    def setUp(self):
        self.games = {name: [((0, -1), (1, 0))] * MIN_SEEDS for name in ("control", "challenge")}
        self.skills = {name: [(True, True)] * MIN_SKILL_TRIALS for name in SKILLS}

    def test_seed_is_one_statistical_unit_across_sides_and_opponents(self):
        gate = promotion_gate(self.games, self.skills)
        self.assertTrue(gate["accepted"])
        self.assertEqual(gate["better"], MIN_SEEDS)
        self.assertEqual(gate["p"], .5 ** MIN_SEEDS)
        for row in self.games.values():
            row[-1] = ((1, 0), (0, -1))
        self.assertTrue(promotion_gate(self.games, self.skills)["accepted"])
        for row in self.games.values():
            row[-8:] = [((0, 0), (0, 0))] * 7 + [row[-1]]
        self.assertFalse(promotion_gate(self.games, self.skills)["accepted"])

    def test_ties_are_neutral_but_weak_or_incomplete_evidence_does_not_pass(self):
        for row in self.games.values():
            row[7:] = [((1, 0), (1, 0))] * 9
        gate = promotion_gate(self.games, self.skills)
        self.assertTrue(gate["accepted"])
        self.assertEqual((gate["better"], gate["tied"], gate["p"]), (7, 9, 1 / 128))
        self.assertFalse(promotion_gate({k: v[:8] for k, v in self.games.items()}, self.skills)["accepted"])
        for row in self.games.values():
            row[6] = row[7]
        self.assertFalse(promotion_gate(self.games, self.skills)["accepted"])

    def test_missing_evidence_or_skill_or_opponent_regression_blocks_promotion(self):
        for games, skills in (({}, self.skills), (self.games, {}),
                              ({"one": self.games["control"]}, self.skills),
                              (self.games | {"new": []}, self.skills),
                              (self.games | {"other": [((3, 2), (1, 2))] * MIN_SEEDS}, self.skills),
                              (self.games, self.skills | {"wall": [(True, False)] * MIN_SKILL_TRIALS})):
            self.assertFalse(promotion_gate(games, skills)["accepted"])
