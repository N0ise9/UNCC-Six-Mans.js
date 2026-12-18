"""Validate the attack starts and actual sequences in RocketSim."""
from dataclasses import asdict
from itertools import combinations, product
from math import dist, hypot
from random import Random
from unittest import TestCase

from arena import Controls
from controller import Controller, _ground, _intercept
from neural_buildup import reset
from neural_coordination import owns_ball
from neural_features import commands, labels
from neural_play import threat
from neural_sequences import Attack
from simulation import Simulation


class BuildupTests(TestCase):
    def test_room_for_a_play_on_both_teams(self):
        for size in (1, 2, 3):
            sim = Simulation(51, size)
            leads = set()
            for team, level, seed in product((0, 1), (0., .5, 1.), range(32)):
                lead = reset(sim, size, team, Random(seed), level)
                leads.add(lead)
                self.assertEqual(lead % 2, team)
                frame = sim.frame(lead)
                self.assertGreater(5120 - frame.ball[1] * frame.me.direction, 3700)
                self.assertEqual(threat(frame, frame.me.direction), 0.)
                for car in (frame.me, *frame.others):
                    self.assertGreater(dist(car.pos, frame.ball), 590)
                    self.assertLess(abs(car.pos[0]), 3500)
                    self.assertLess(abs(car.pos[1]), 4600)
                for a, b in combinations((frame.me, *frame.others), 2):
                    self.assertGreater(dist(a.pos, b.pos), 600)
                self.assertFalse(owns_ball(frame))
            self.assertEqual(leads, set(range(2 * size)))

    def test_idle_and_blind_straight_lines_cannot_collect(self):
        for size in (1, 2, 3):
            sim = Simulation(82, size)
            for team, level, seed in product((0, 1), (0., 1.), (2, 12, 27, 44)):
                for fixed in (Controls(), Controls(1.), Controls(1., boost=True), Controls(1., jump=True, boost=True)):
                    with self.subTest(size=size, team=team, seed=seed, level=level, action=fixed):
                        reset(sim, size, team, Random(seed), level)
                        actions = [Controls()] * (2 * size)
                        actions[team::2] = [fixed] * size
                        for _ in range(30 if fixed.throttle else 180):
                            self.assertFalse(sim.step_neural(*actions))
                            self.assertFalse(any(f.touched for f in sim._frames))

    def _pilot(self, size, team, seed, receive=True):
        """Exercise the real scorer with discrete controls and active defenders."""
        sim = Simulation(335, size)
        lead = reset(sim, size, team, Random(seed), 0.)
        seats = list(range(team, size * 2, 2))
        pilots = [Controller() for _ in sim._cars]
        attack = Attack(size)
        if size > 1:
            outlet = max((i for i in seats if i != lead),
                         key=lambda i: sim.frame(i).me.pos[1] * sim.frame(i).me.direction)
            target = sim.frame(outlet).me.pos
        released = False

        def drive(i):
            frame = sim.frame(i)
            if i % 2 != team:
                return pilots[i].drive(frame, "challenge" if dist(frame.me.pos, frame.ball) < 3200 else "shadow")
            if size == 1:
                return pilots[i].drive(frame, "strike" if "advanced" in attack.stages else "control")
            if i == lead and not released:
                _, point = _intercept(frame, True)
                dx, dy = target[0] - point[0], target[1] - point[1]
                offset = min(350, .23 * dist(frame.me.pos[:2], point[:2])) / max(1, hypot(dx, dy))
                return _ground(frame.me, (point[0] - dx * offset, point[1] - dy * offset, 0.), "strike", 1800)
            if i == outlet:
                return pilots[i].drive(frame, "challenge") if receive and released else Controls()
            return pilots[i].drive(frame, "support")

        for tick in range(1, 126):
            before = [sim.frame(i) for i in seats]
            actions = [commands(labels(asdict(drive(i)))) for i in range(size * 2)]
            goal = sim.step_neural(*actions)
            released |= sim.frame(lead).touched
            blocked = any(sim.frame(i).touched for i in range(1 - team, size * 2, 2))
            scores = sim.frame(lead).scores
            attack.step(tick, before, [sim.frame(i) for i in seats], actions[team::2], blocked,
                        scores[team] - scores[1 - team], [0.] * size, threat)
            if goal or blocked:
                break
        return scores[team], attack.stages

    def test_control_then_accelerate_the_shot_through_goal(self):
        for team in (0, 1):
            goals, stages = self._pilot(1, team, 44)
            self.assertEqual(goals, 1)
            self.assertEqual(stages, {"controlled", "advanced", "shots", "goals"})

    def test_steered_release_needs_a_moving_receiver(self):
        for size, team in product((2, 3), (0, 1)):
            self.assertIn("assisted", self._pilot(size, team, 27)[1])
            self.assertNotIn("assisted", self._pilot(size, team, 27, receive=False)[1])
