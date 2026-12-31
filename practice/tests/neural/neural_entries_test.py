"""Floor approaches require an active choice and a useful contact."""
from itertools import combinations, product
from math import dist
from random import Random
from unittest import TestCase

from arena import Controls
from neural_entries import KINDS, paired_kind, pilot, reset
from neural_play import ScriptedTeam
from neural_trials import CoreAttempt
from simulation import Simulation


class EntryTests(TestCase):
    def test_seeded_low_and_high_opportunities_differ_only_in_ball_motion(self):
        for size in (1, 2, 3):
            sim = Simulation(38, size)
            wings = set()
            for slot, level, seed in product(range(size * 2), (0., 1.), range(15)):
                reset(sim, size, slot, Random(seed), level, kind="low")
                low = sim.frame(slot)
                kind = paired_kind(Random(seed))
                reset(sim, size, slot, Random(seed), level, kind=kind)
                high = sim.frame(slot)
                self.assertEqual((low.ball, low.me, low.others), (high.ball, high.me, high.others))
                self.assertTrue(high.me.grounded)
                self.assertLess(high.me.pos[2], 22)
                self.assertGreater(dist(high.me.pos, high.ball), 950)
                self.assertFalse(high.kickoff or high.touched)
                self.assertEqual(high.me.team, slot % 2)
                wings.add((kind, high.ball[0] > 0))
                if kind == "wall":
                    self.assertGreater(high.ball[0] * high.velocity[0], 0)
                    self.assertLess(low.ball[0] * low.velocity[0], 0)
                else:
                    self.assertGreater(high.velocity[2], 600)
                    self.assertLess(low.velocity[2], 0)
                for a, b in combinations((high.me, *high.others), 2):
                    self.assertGreater(dist(a.pos, b.pos), 650)
            self.assertEqual(len(wings), 4)

    def test_launch_climb_or_ground_touch_against_active_rivals(self):
        for size in (1, 2, 3):
            sim = Simulation(62, size)
            for team, kind in product((0, 1), KINDS):
                slot = 2 * (size - 1) + team
                seeds = {"wall": (1, 8), "aerial": (2, 5), "low": (2, 8)}
                for seed in seeds[kind]:
                    with self.subTest(size=size, slot=slot, kind=kind, seed=seed):
                        reset(sim, size, slot, Random(seed), .5, kind=kind)
                        lead = sim.frame(slot)
                        trial = CoreAttempt(kind, lead) if kind != "low" else None
                        rivals, allies = ScriptedTeam("aggressive"), ScriptedTeam("defensive")
                        turned = launched = climbing = False
                        for tick in range(35):
                            frames = [sim.neural_frame(i) for i in range(2 * size)]
                            before = frames[slot]
                            actions = [None] * (2 * size)
                            actions[team::2] = allies(frames[team::2], tick == 0)
                            actions[1-team::2] = rivals(frames[1-team::2], tick == 0)
                            command = actions[slot] = pilot(kind, before, tick)
                            sim.step_neural(*actions)
                            after = sim.frame(slot)
                            me = after.me
                            turned |= (before.me.grounded and abs(command.steer) > .25
                                       and abs(me.yaw - before.me.yaw) > .01)
                            launched |= command.jump and before.me.grounded and not me.grounded
                            climbing |= me.grounded and abs(me.pos[0]) > 4020 and 245 < me.pos[2] < 490
                            self.assertFalse(any(f.touched for i, f in enumerate(sim._frames) if i != slot))
                            if trial:
                                trial.step(after, command)
                            if after.touched:
                                break
                        self.assertTrue(after.touched and turned)
                        self.assertGreater(dist(me.pos, lead.me.pos), 900)
                        self.assertGreater(dist(after.velocity, before.velocity), 500)
                        self.assertGreater(after.velocity[1] * me.direction, 500)
                        self.assertEqual(launched, kind == "aerial")
                        self.assertEqual(climbing, kind == "wall")
                        self.assertEqual(me.grounded, kind != "aerial")
                        if kind == "low":
                            self.assertLess(me.pos[2], 40)
                        else:
                            self.assertGreater(me.pos[2], 480)
                            self.assertTrue(trial.success)

    def test_straight_runs_and_the_wrong_choice_miss_the_window(self):
        sim = Simulation(55, 1)
        for high, seed in (("wall", 1), ("wall", 8), ("aerial", 2), ("aerial", 5)):
            for kind, wrong in ((high, "low"), ("low", high)):
                for fixed in (Controls(), Controls(1.), Controls(1., boost=True), Controls(1., jump=True, boost=True), None):
                    with self.subTest(kind=kind, seed=seed, fixed=fixed):
                        reset(sim, 1, 0, Random(seed), .5, kind=kind)
                        for tick in range(35):
                            command = fixed or pilot(wrong, sim.neural_frame(0), tick)
                            sim.step_neural(command, Controls())
                            self.assertFalse(sim.frame(0).touched)

    def test_invalid_requests_do_not_reset_a_live_play(self):
        sim = Simulation(9, 2)
        sim.reset("kickoff")
        start = sim.frame(0)
        for size, slot, level, kind in ((1, 0, .2, "low"), (2, 4, .4, "wall"), (2, 0, 1.1, "aerial"),
                                        (2, 0, 0., "jump")):
            with self.assertRaises(ValueError):
                reset(sim, size, slot, Random(17), level, kind=kind)
        self.assertEqual(sim.frame(0), start)
