"""Physical controls required for the uncued two-dash acceleration lesson."""
from dataclasses import replace
from math import pi
from unittest import TestCase

import RocketSim as rs

from arena import Controls
from neural_chain import Chain
from neural_trials import _car
from simulation import Simulation


class ChainTests(TestCase):
    def test_both_dodges_accelerate_with_a_real_reset_in_between(self):
        sim = Simulation(11)
        for slot, speed, delay in ((0, 1080, 3), (1, 1200, 4), (0, 1330, 2)):
            for route in ("chain", "hold_jump", "no_lift", "single", "no_reset"):
                with self.subTest(slot=slot, speed=speed, route=route):
                    d = 1 if slot == 0 else -1
                    sim.fresh_cars()
                    sim._begin(False)
                    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, d * 1900, 93)))
                    sim._cars[slot].set_state(_car(0, -d * 3300, 17, d * pi / 2, speed, 0))
                    sim._cars[1-slot].set_state(_car(2500, 2800, 17, 0, 0, 0))
                    sim._observe()
                    check = Chain(slot)
                    impulses = []
                    for phase in range(-delay, 34):
                        before = sim.neural_frame(slot)
                        control = check.action(before, phase)
                        if route == "hold_jump":
                            control = replace(control, jump=phase >= 0)
                        if route == "no_lift" and phase < 4:
                            control = replace(control, pitch=0.)
                        if route == "single" and impulses:
                            control = replace(control, jump=False)
                        if route == "no_reset" and impulses:
                            control = replace(control, jump=phase == impulses[0] + 2, pitch=-1.)
                        commands = [Controls(), Controls()]
                        commands[slot] = control
                        sim.step_neural(*commands)
                        if phase < 0:
                            continue
                        after = sim.neural_frame(slot)
                        _, landed = check.step(sim, before, after, control, False)
                        if check.dashes > len(impulses):
                            impulses.append(phase)
                            self.assertGreater(d * (after.me.vel[1] - before.me.vel[1]), 250)
                            self.assertTrue(before.flip_available and not before.me.grounded)
                            self.assertLess(before.me.pos[2], 70)
                        if check.closed:
                            break
                    self.assertEqual(landed, route == "chain")
                    if landed:
                        self.assertTrue(check.reloaded and after.me.grounded)
                        self.assertEqual(len(impulses), 2)
                        self.assertLess(impulses[1] - impulses[0], 8)
                        self.assertGreater(d * after.me.vel[1], 2100)
