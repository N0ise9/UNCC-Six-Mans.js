"""Failure costs, causal touches, active landings and evidence boundaries."""
from collections import Counter
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Car, Controls, Frame
from drill_audit import EXTENDED, PROBES, probe
from neural_play import Arena, GAMMA
from neural_train import mechanics_revision
from neural_trials import CoreAttempt, reset_skill
from simulation import Simulation


TEACHER = dict(live={}, prior={}, replays={}, timing={})


class IntegrityTests(TestCase):
    def test_approach_and_mid_mechanic_practice_both_reachable_on_both_teams(self):
        sim = Simulation(41, 2)
        for skill in ("aerial", "wall"):
            for slot in (2, 3):
                heights = []
                for seed in range(12):
                    reset_skill(sim, 2, slot, skill, Random(seed), .2, approaches=True)
                    heights.append(sim.frame(slot).me.pos[2])
                self.assertLess(min(heights), 30)
                self.assertGreater(max(heights), 200)

    def test_blind_tumble_and_held_pitch_do_not_solve_the_core_drills(self):
        sim = Simulation(8)
        for skill, probes in (("recovery", ("roll", "roll2")), ("aerial", ("up",)),
                              ("wall", ("wiggleboost", "spam"))):
            for name in probes:
                for level in (0., .5, 1.):
                    for seed in range(3):
                        with self.subTest(skill=skill, name=name, level=level, seed=seed):
                            self.assertFalse(probe(skill, 1, seed, level, EXTENDED[name], arena=sim))

    def test_a_turn_and_coast_does_not_finish_the_rebound_or_the_return_to_play(self):
        # Fixed regressions from the wide probe sweep. These include a wall
        # skid, an escaping loose ball and a missed approach after an evade.
        sim = Simulation(33)
        for skill, action, seed, level in (("wall", "drift", 0, 0.), ("control", "wobble", 0, 0.),
                                           ("pass_play", "turn_tap", 1, 0.), ("demo", "lean", 0, 0.),
                                           ("avoid_demo", "turn_tap", 1, 1.)):
            with self.subTest(skill=skill):
                self.assertFalse(probe(skill, 1, seed, level, EXTENDED[action], arena=sim))

    def test_failed_attempts_cannot_profit_from_an_early_bonus_even_at_timeout(self):
        field = Arena(1, Random(7), "mechanics")
        totals = []
        for bonus in (0., .16, .75):
            field.drill_balance, field.succeeded = 0., False
            credits = [field._practice_reward(bonus if t == 0 else 0., t == 89) for t in range(90)]
            self.assertEqual(credits[0], bonus)
            totals.append(sum(r * GAMMA**i for i, r in enumerate(credits)))
        self.assertLess(totals[0], totals[1])
        self.assertLess(totals[1], totals[2])
        self.assertLess(totals[2], 0)
        field.drill_balance, field.succeeded = 0., True
        self.assertEqual(field._practice_reward(.9, True), .9)

    def test_no_partial_credit_or_staged_success_from_one_pulse(self):
        field = Arena(1, Random(45), "mechanics")
        for skill in ("flick", "chain_reset", "catch", "ground_air", "bounce_dribble"):
            with patch.object(field.schedule, "next", return_value=skill):
                field.reset(TEACHER, [], [], {})
            for t in range(90):
                reward, done, _ = field.act(PROBES["tap"](t))
                self.assertLessEqual(reward, 0., skill)
                if done:
                    break
            self.assertTrue(done)
            self.assertFalse(field.succeeded)
            self.assertEqual(field.drill.reached, 0)

    def test_high_miss_does_not_count_as_shooting_on_target(self):
        for team in (0, 1):
            d = 1 - 2 * team
            car = Car(0, team, (80, d*2100, 17), (0, d*1100, 0), 1.4*d, 90)
            start = Frame(0, car, (), (0, d*3000, 93), (0, 0, 0))
            approach = replace(start, me=replace(car, yaw=1.57*d), time=.2)
            for strict, vz, expected in ((True, 0, True), (True, 1450, False), (False, 1450, True)):
                trial = CoreAttempt("ground", start, strict=strict)
                trial.step(approach, Controls(1, steer=d))
                shot = replace(approach, touched=True, time=.45, velocity=(0, 1800*d, vz))
                self.assertEqual(trial.step(shot, Controls(1)), expected)

    def test_late_kickoff_reply_is_not_a_tie_in_the_same_decision(self):
        sim = Simulation(12)
        sim.reset("kickoff")
        start = sim.frame(0)
        before = sim._frames
        for rival_tick in (237, 238, 239):
            trial = CoreAttempt("kickoff", start)
            hit = replace(start, time=2., kickoff=False, touched=True, velocity=(0, 1100, 0),
                          me=replace(start.me, yaw=start.me.yaw+.1, boost=5))
            sim._frames = (hit, replace(before[1], touched=True))
            sim.opening_hits = {0: 238, 1: rival_tick}
            trial.observe(sim, 0, Controls(1., steer=1., boost=True))
            self.assertEqual(trial.beaten, rival_tick < 238)
            self.assertEqual(trial.contact is not None, rival_tick >= 238)

    def test_teammate_cannot_rescue_a_kickoff_but_rival_reply_is_part_of_test(self):
        start = Frame(0, Car(0, 0, (0, -3000, 17), (0, 0, 0), 1.5, 33), (),
                      (0, 0, 93), (0, 0, 0), kickoff=True)
        hit = replace(start, time=1.9, kickoff=False, touched=True, velocity=(0, 1100, 0),
                      me=replace(start.me, yaw=1.57, boost=5))
        for ally in (False, True):
            trial = CoreAttempt("kickoff", start)
            trial.step(hit, Controls(1, steer=1, boost=True))
            self.assertIsNotNone(trial.contact)
            reply = replace(hit, time=2.4, ball=(0, 430, 93), touched=False)
            self.assertEqual(trial.step(reply, Controls(), True, ally), not ally)

    def test_pre_revision_results_stay_archived_across_restarts(self):
        counts = Counter(mechanics_revision=8, generation=140, steps=1234, practice_2_ground_anchor=67,
                         transfer_2_guidedWon=876, drill_catch_2_won=99, wall_won=432, wall=540)
        mechanics_revision(counts)
        self.assertEqual(counts["mechanics_start"], 141)
        self.assertEqual(counts["legacy8_practice_2_ground_anchor"], 67)
        self.assertEqual(counts["legacy8_transfer_2_guidedWon"], 876)
        self.assertEqual(counts["legacy8_drill_catch_2_won"], 99)
        self.assertEqual(counts["legacy8_wall_won"], 432)
        self.assertNotIn("wall", counts)
        counts["wall"] += 1
        mechanics_revision(counts)
        self.assertEqual((counts["wall"], counts["steps"], counts["generation"]), (1, 1234, 140))
