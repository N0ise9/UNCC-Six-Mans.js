"""Open approach checks, including the 120 Hz RocketSim dodge impulse."""
from dataclasses import replace
from math import pi
import unittest

from arena import Car, Controls, Frame
from match_travel import travel
from neural_intercept import intercepts
from simulation import Simulation, rs


def scene():
    me = Car(1, 0, (-2300., 800., 17.), (1400., 0., 0.), 0., 0.)
    return Frame(10., me, (), (1250., 800., 93.), (0., 0., 0.), flip_available=True)


def launch(f, key="speed_flip"):
    return travel(f, key, intercepts(f)[f.me.id])


class OpenRun(unittest.TestCase):
    def test_reject_short_approach_bad_traction_and_crossing_traffic(self):
        f = scene()
        self.assertIsNotNone(launch(f))
        self.assertIsNotNone(launch(f, "speed"))
        self.assertIsNone(launch(f, "defense"))
        blocker = Car(2, 1, (-1350., 1700., 17.), (0., -1800., 0.), 0., 0.)
        for other in (blocker, replace(blocker, team=0), replace(blocker, pos=f.ball)):
            self.assertIsNone(launch(replace(f, others=(other,))))
        for bad in (replace(f, ball=(-500., 800., 93.)), replace(f, kickoff=True),
                    replace(f, touched=True), replace(f, flip_available=False),
                    replace(f, flip_available=None), replace(f, me=replace(f.me, boost=65.)),
                    replace(f, me=replace(f.me, yaw=.3)), replace(f, me=replace(f.me, grounded=False)),
                    replace(f, me=replace(f.me, angular=(0., 0., 2.)))):
            self.assertIsNone(launch(bad))

    def test_abort_before_second_jump_after_deflection_or_change_of_play(self):
        f = scene()
        run = launch(f)
        now = replace(f, time=f.time+13/120, me=replace(f.me, grounded=False))
        self.assertTrue(run.active(now))
        for changed in (replace(now, touched=True), replace(now, kickoff=True),
                        replace(now, me=replace(now.me, demolished=True)),
                        replace(now, velocity=(0., 1250., 0.)), replace(now, time=0.),
                        replace(now, flip_available=False), replace(now, time=f.time+2.)):
            self.assertFalse(run.active(changed))

    def test_distant_recovery_is_distinct_from_diving_into_a_threat(self):
        f = scene()
        me = replace(f.me, pos=(0., 3500., 17.), yaw=-pi/2, vel=(0., -1400., 0.))
        other = Car(2, 1, (0., -2350., 17.), (0., 0., 0.), pi/2, 0.)
        f = replace(f, me=me, others=(other,), ball=(0., -2500., 93.))
        self.assertIsNotNone(launch(f))
        self.assertIsNone(launch(replace(f, velocity=(0., -1500., 0.))))

    def test_actual_fuel_free_dodge_and_landing(self):
        for speed in (1100., 1400., 1600., 1775.):
            sim = Simulation(182)
            sim.reset("midfield")
            car, other = sim._cars
            car.set_state(rs.CarState(pos=rs.Vec(-2300, 800, 17), vel=rs.Vec(speed, 0, 0), boost=0))
            other.set_state(rs.CarState(pos=rs.Vec(-1500, 3000, 17)))
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(1250, 800, 93)))
            sim._observe()
            run = launch(sim.neural_frame(0))
            self.assertIsNotNone(run)
            jumped, flipped, presses = False, False, []
            for tick in range(175):
                f = sim.neural_frame(0)
                if not run.active(f):
                    break
                cmd = run.command(f)
                self.assertFalse(cmd.boost)
                if cmd.jump and not jumped:
                    presses.append(tick)
                jumped = cmd.jump
                sim._apply([cmd, Controls()])
                sim._arena.step(1)
                flipped |= car.get_state().has_flipped
                sim._observe()
            self.assertEqual(presses, [0, 13])
            self.assertTrue(flipped)
            self.assertTrue(f.me.grounded)
            self.assertLess(tick, 160)
            self.assertLess(abs(f.me.pitch), .15)
            self.assertGreater(f.me.vel[0]-speed, 450.)
            self.assertLess(abs(f.me.pos[1]-800.), 5.)
