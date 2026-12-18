"""Exercise each objective with real 120 Hz collisions and 15 Hz controls."""
from math import dist
from random import Random
import sys
import unittest

from arena import Controls
from neural_awareness import SKILLS, _aim, reset
from simulation import Simulation


def driver(skill, drill, frame, tick):
    """Simple examples for fixed test starts, never used for training."""
    me, ball, vel = frame.me, frame.ball, frame.velocity

    def steer(x, y):
        angle = _aim(me, x - me.pos[0], y - me.pos[1])
        return max(-1., min(1., 2.8 * angle - .2 * me.angular[2]))

    if skill == "demo":
        target = min((c for c in frame.others if c.team != me.team), key=lambda c: dist(c.pos, me.pos))
        return Controls(1., steer(target.pos[0], target.pos[1] + .25 * target.vel[1]), boost=True)
    if skill == "avoid_demo":
        return Controls(.35, jump=7 <= tick <= 10)
    if skill == "fake":
        return Controls(-1. if drill.cue is not None and frame.time - drill.cue < .26 else 1.)
    if skill == "reaction":
        if drill.cue is None:
            return Controls(.25)
        lead = dist(me.pos, ball) / 2100
        return Controls(1., steer(ball[0] + lead * vel[0], ball[1] + lead * vel[1]),
                        jump=dist(me.pos, ball) < 660)
    if skill == "trajectory":
        if drill.cue is None:
            side = 1 if ball[0] > 0 else -1
            return Controls(.65, steer(side * 3260, ball[1] - .6 * me.direction * 950))
        return Controls(1., steer(ball[0] + .3 * vel[0], ball[1] + .3 * vel[1]))
    return Controls(.65, steer(ball[0] + .5 * vel[0], ball[1]))


class AwarenessTests(unittest.TestCase):
    def play(self, sim, slot, skill, level, override=None):
        rng = Random(5)
        drill = reset(sim, len(sim._cars) // 2, slot, skill, rng, level)
        total = 0.
        for tick in range(90):
            before = sim.frame(slot)
            command = override or driver(skill, drill, before, tick)
            controls = [Controls()] * len(sim._cars)
            controls[slot] = command
            original = controls.copy()
            drill.override(sim, controls, tick)
            self.assertEqual(controls[slot % 2::2], original[slot % 2::2])
            goal = sim.step_neural(*controls)
            after = sim.frame(slot)
            reward, success = drill.step(sim, before, after, command, goal or tick == 89)
            total += reward
            if drill.failed or success:
                self.assertEqual(drill.step(sim, before, after, command, True), (0., success))
                break
        self.assertLessEqual(total, 1.1)
        self.assertEqual(total > 0., success)
        return success

    def test_all_objectives_possible_in_both_directions(self):
        for size in (1, 2, 3):
            sim = Simulation(17, size)
            for slot in (2 * size - 2, 2 * size - 1):
                for skill in SKILLS:
                    with self.subTest(size=size, slot=slot, skill=skill):
                        self.assertTrue(self.play(sim, slot, skill, 0.))

    def test_unresponsive_controls_never_succeed(self):
        sim = Simulation(3)
        for level in (0., .5, 1.):
            for skill in SKILLS:
                for fixed in (Controls(), Controls(1.), Controls(1., boost=True), Controls(1., jump=True)):
                    with self.subTest(level=level, skill=skill, controls=fixed):
                        self.assertFalse(self.play(sim, 1, skill, level, fixed))

    def test_demolition_by_ally_excluded_and_callback_released(self):
        sim = Simulation(7, 2)
        drill = reset(sim, 2, 0, "demo", Random(3), 0.)
        learner, ally = sim._cars[0], sim._cars[2]
        start = learner.get_state()
        learner.set_state(ally.get_state())
        ally.set_state(start)
        sim._observe()
        for tick in range(30):
            controls = [Controls(), Controls(), driver("demo", drill, sim.frame(2), tick), Controls()]
            before = sim.frame(0)
            drill.override(sim, controls, tick)
            sim.step_neural(*controls)
            _, success = drill.step(sim, before, sim.frame(0), controls[0], False)
            self.assertFalse(success)
            if drill.failed:
                break
        self.assertEqual(drill.demos, [(ally.id, sim.frame(1).me.id)])
        self.assertEqual(sys.getrefcount(drill.demos), 2)

    def test_bad_inputs(self):
        sim = Simulation(9)
        for slot, skill, level in ((2, "demo", 0), (0, "fake", 1.1), (1, "unknown", .5)):
            with self.assertRaises(ValueError):
                reset(sim, 1, slot, skill, Random(5), level)


if __name__ == "__main__":
    unittest.main()
