"""Reproducible starts and action sequences for the tactical drills."""
from random import Random
import unittest

from RocketSim import Vec

from arena import Controls
from neural_tactics import SKILLS, _steer, reset
from simulation import Simulation


def example(skill, drill, tick, frame):
    me = frame.me
    aim = _steer(me, *frame.ball[:2])
    if skill == "boost_steal":
        return Controls(1., _steer(me, *drill.pad))
    if skill == "small_pads":
        return Controls(1., _steer(me, 0., me.pos[1] + me.direction * 700))
    if skill == "low_boost_save":
        return Controls(1., _steer(me, frame.ball[0], me.pos[1] + me.direction * 400))
    if skill == "challenge":
        return Controls(1., aim, jump=8 <= tick <= 10)
    if skill == "fake_challenge":
        braking = drill.cue is not None and drill.other is None
        return Controls(-1. if braking else 1., jump=11 <= tick <= 13)
    if skill == "squishy_save":
        return Controls(1., jump=2 <= tick <= 4)
    if skill == "backboard_clear":
        return Controls(1., jump=3 <= tick <= 5, boost=True)
    if skill == "air_bump":
        return Controls(1., jump=3 <= tick <= 4, boost=tick < 16)
    if skill == "pass_play":
        return Controls(1., aim if drill.first is None else 0., boost=drill.size == 1 and drill.first is not None)
    return Controls(1., aim)


class TacticalTests(unittest.TestCase):
    def play(self, sim, skill, slot, level=0., driver=None, remove_rival=False):
        size = len(sim._cars) // 2
        drill = reset(sim, size, slot, skill, Random(5), level)
        if remove_rival:
            rival = sim._cars[slot ^ 1]
            state = rival.get_state()
            state.pos = Vec(-2500, 2500, 17)
            rival.set_state(state)
            sim._observe()
        total = 0.
        for tick in range(90):
            before = sim.frame(slot)
            controls = [Controls()] * (size * 2)
            controls[slot] = driver(tick) if driver else example(skill, drill, tick, before)
            ours = controls[slot % 2::2]
            drill.override(sim, controls, tick)
            self.assertEqual(controls[slot % 2::2], ours)
            done = sim.step_neural(*controls) or tick == 89
            after = sim.frame(slot)
            reward, success = drill.step(sim, before, after, controls[slot], done)
            total += reward
            if done or success or drill.failed:
                self.assertEqual(drill.step(sim, before, after, controls[slot], True), (0., success))
                break
        self.assertLessEqual(total, 1.100001)
        self.assertEqual(total > 0., success)
        return drill

    def test_real_physics_successes(self):
        for skill in SKILLS:
            for slot in (0, 1):
                with self.subTest(skill=skill, slot=slot):
                    drill = self.play(Simulation(17), skill, slot)
                    self.assertTrue(drill.success)
                    if skill == "pass_play":
                        self.assertTrue(drill.rebound)

    def test_connected_team_passes(self):
        for size in (2, 3):
            sim = Simulation(17, size)
            for slot in range(2 * size):
                with self.subTest(size=size, slot=slot):
                    result = self.play(sim, "pass_play", slot)
                    self.assertTrue(result.success)
                    self.assertTrue(sim.frame((slot + 2) % (2 * size)).touched)

    def test_small_pad_route_starts_at_the_first_pad_in_both_directions(self):
        for slot in (0, 1):
            sim = Simulation(7)
            for level, required in ((0., 2), (.6, 3)):
                drill = self.play(sim, "small_pads", slot, level)
                self.assertTrue(drill.success)
                self.assertEqual(drill.route, [-2816, -1024, 1024][:required])

    def test_unresponsive_and_uncontested_starts_do_not_count(self):
        sim = Simulation(7)
        for skill in SKILLS:
            for level in (0., .5, 1.):
                for fixed in (Controls(), Controls(1.), Controls(1., boost=True),
                              Controls(1., jump=True), Controls(1., jump=True, boost=True)):
                    with self.subTest(skill=skill, level=level, controls=fixed):
                        self.assertFalse(self.play(sim, skill, 1, level, lambda tick: fixed).success)
        for steer in (-1., 1.):
            for skill in ("boost_steal", "challenge", "small_pads"):
                with self.subTest(skill=skill, steer=steer):
                    def wiggle(tick):
                        return Controls(1., steer if tick % 2 else -steer)
                    self.assertFalse(self.play(sim, skill, 1, driver=wiggle).success)
        for skill in ("boost_steal", "challenge", "fake_challenge", "air_bump"):
            with self.subTest(skill=skill):
                self.assertFalse(self.play(sim, skill, 0, remove_rival=True).success)


if __name__ == "__main__":
    unittest.main()
