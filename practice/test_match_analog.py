"""Verify the learner's analog policy, RLBot wire format and actual physics together."""
from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from rlbot import flat

from arena import Controls
from bot import output
from match_exchange import values
from match_free_play import Adapter
from match_freedom import Direct, SHAPES
from match_live import Driver
from simulation import Simulation, rs


def actor_for(command, reference=None):
    """Use real inference with the last layer biased to a known, exact target."""
    weights = tuple(np.zeros(shape, np.float32) for shape in SHAPES)
    target = np.array(values(command))
    proposal = np.array(values(reference or Controls()))
    latent = (target[:5]-proposal[:5]) / (1.+abs(proposal[:5]))
    weights[-1][:5] = np.arctanh(latent/1.1)
    weights[-1][10:13] = np.where(target[5:] != proposal[5:], 18., -18.)
    return Direct(weights) if reference is None else weights


class AnalogControls(TestCase):
    def setUp(self):
        self.sim = Simulation(23, 1)

    def drive(self, target, *, speed=0., air=False, windows=1, reference=None):
        sim = self.sim
        sim.fresh_cars()  # Do not carry suspension impulses from previous commands.
        sim.reset("midfield")
        sim.brake_slots = (0,)
        sim._cars[0].set_state(rs.CarState(
            pos=rs.Vec(0., -2200., 800. if air else 17.), vel=rs.Vec(speed, 0., 0.),
            rot_mat=rs.Angle().as_rot_mat(), boost=70., is_on_ground=not air,
            wheels_with_contact=(not air,)*4))
        sim._observe()
        actor = actor_for(target, reference)
        session = SimpleNamespace(actor=actor, weights=(), home=None)
        if reference is None:
            live = Driver(session)
        else:
            # Isolate the residual policy with a known base motor command.
            seat = SimpleNamespace(key="pathing", drive=lambda *args: reference,
                                   motor=SimpleNamespace(refine=lambda frame: reference))
            with patch("match_rollout.Seat", return_value=seat):
                live = Driver(session)
        training = Adapter(actor, None)
        packets = []

        def compare():
            # The SDK serializes ControllerState inside PlayerInput.
            packet = flat.PlayerInput(0, output(live.last))
            wire = flat.PlayerInput.unpack(packet.pack()).controller_state
            physical = sim._cars[0].get_controls()
            self.assertEqual(values(wire), values(physical))
            packets.append(wire)

        def refine(tick, frames):
            compare()
            live.step(sim.neural_frame(0))
            return training.refine(frames[0], reference), Controls()

        with patch.object(live.direct, "step", wraps=live.direct.step) as decisions:
            for _ in range(windows):
                frame = sim.neural_frame(0)
                live.step(frame)
                command, _ = training.step(frame, None, reference, key=None if live.autonomous else "pathing")
                self.assertFalse(sim.step_neural(command, Controls(), refine=refine))
                compare()
                training.executed(Controls(*values(sim._cars[0].get_controls())))
            self.assertEqual(decisions.call_count, windows)
        self.assertEqual(len(packets), 8*windows)
        return packets, sim.frame(0).me

    def test_fractional_axes_survive_all_eight_button_combinations(self):
        for buttons in product((False, True), repeat=3):
            target = Controls(.3917, -.013, .079, -.417, .8273, *buttons)
            for packet in self.drive(target, air=True)[0]:
                np.testing.assert_allclose(values(packet)[:5], values(target)[:5], atol=2e-7)
                self.assertEqual(values(packet)[5:], buttons)

    def test_even_one_percent_commands_move_the_car_in_the_requested_direction(self):
        for axis in ("throttle", "steer", "pitch", "yaw", "roll"):
            for sign in (-1, 1):
                previous = 0.
                for strength in (.01, .213, .872):
                    with self.subTest(axis=axis, sign=sign, strength=strength):
                        command = Controls(**{axis: sign*strength})
                        _, car = self.drive(command, windows=2, speed=950. if axis == "steer" else 0.,
                                            air=axis in ("pitch", "yaw", "roll"))
                        movement = {"throttle": car.vel[0], "steer": car.vel[1],
                                    "pitch": car.pitch, "yaw": car.yaw, "roll": car.roll}[axis]
                        self.assertGreater(sign*movement, previous)
                        previous = sign*movement

    def test_brake_duty_accumulates_across_windows_and_switches_to_analog_reverse(self):
        for sign in (-1, 1):
            for amount in (.01, .369):
                packets, car = self.drive(Controls(-sign*amount), speed=sign*1500., windows=8)
                pedals = [p.throttle for p in packets]
                self.assertEqual(set(pedals), {0., -sign})
                self.assertEqual(pedals.count(-sign), round(len(pedals)*amount))
                self.assertTrue(25. < sign*car.vel[0] < 1500.)
            packets, car = self.drive(Controls(-sign*.349), speed=sign*170., windows=8)
            self.assertIn(-sign, [p.throttle for p in packets])
            self.assertAlmostEqual(packets[-1].throttle, -sign*.349, places=6)
            self.assertLess(sign*car.vel[0], -25.)

    def test_assisted_can_reverse_an_existing_proposal_and_toggle_individual_buttons(self):
        proposal = Controls(1., -.75, .33, -.44, .62, True, False, True)
        target = Controls(-.2917, .278, -.613, .019, -.002, False, True, True)
        for packet in self.drive(target, air=True, reference=proposal)[0]:
            np.testing.assert_allclose(values(packet)[:5], values(target)[:5], atol=2e-7)
            self.assertEqual(values(packet)[5:], values(target)[5:])
