"""Open approach checks, including the 120 Hz RocketSim dodge impulse."""
from dataclasses import replace
from math import pi
import unittest

from arena import Car, Controls, Frame
from match_support import support_target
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

    def test_open_support_run_keeps_cover_and_rejects_a_counter(self):
        f = scene()
        me = replace(f.me, pos=(0., -3800., 17.), vel=(0., 950., 0.), yaw=pi/2, boost=36.)
        mate = Car(3, 0, (1100., 3300., 17.), (0., 300., 0.), pi/2, 15.)
        f = replace(f, me=me, others=(mate,), ball=(1500., 3600., 93.))

        def get(frame, target=(0., 150., 0.)):
            return travel(frame, "positioning", intercepts(frame)[me.id], target=target, support=True)

        self.assertIsNotNone(get(f))
        self.assertIsNone(get(f, (0., 3300., 0.)))
        self.assertIsNone(get(replace(f, velocity=(0., -2300., 0.))))
        rival = Car(2, 1, (1500., 3700., 17.), (0., -650., 0.), -pi/2, 12.)
        self.assertIsNone(get(replace(f, others=(mate, rival))))
        self.assertIsNone(get(replace(f, prediction=((1., (0., -2310., 95.)),))))

    def test_only_use_a_reachable_pad_with_an_uncontested_landing(self):
        f = replace(scene(), pads=((1200., 800., False, 0.),), ball=(1000., 2600., 93.))

        def get(frame, target=(1200., 800., 0.)):
            return travel(frame, "small_pads", intercepts(frame)[f.me.id], target=target)

        self.assertIsNotNone(get(f))
        self.assertIsNone(get(f, None))
        self.assertIsNone(get(replace(f, pads=((1200., 800., False, 3.),))))
        self.assertIsNone(get(replace(f, pads=((100., 800., False, 0.),)), (100., 800., 0.)))
        rival = Car(2, 1, (1000., 2650., 17.), (0., -200., 0.), -pi/2, 40.)
        self.assertIsNone(get(replace(f, others=(rival,))))

    def test_approach_does_not_override_an_aerial_challenge_or_wall(self):
        f = scene()
        hit = intercepts(f)[f.me.id]
        self.assertIsNotNone(travel(f, "power_shot", hit))
        self.assertIsNone(travel(f, "aerial", hit))
        self.assertIsNone(travel(f, "speed", replace(hit, point=(1250., 800., 540.))))
        self.assertIsNone(travel(f, "challenge", replace(hit, time=1.22)))
        wall = replace(f, me=replace(f.me, pos=(1100., 800., 17.)), ball=(3950., 800., 93.))
        self.assertIsNone(launch(wall))

    def test_distant_recovery_is_distinct_from_diving_into_a_threat(self):
        f = scene()
        me = replace(f.me, pos=(0., 3500., 17.), yaw=-pi/2, vel=(0., -1400., 0.))
        other = Car(2, 1, (0., -2350., 17.), (0., 0., 0.), pi/2, 0.)
        f = replace(f, me=me, others=(other,), ball=(0., -2500., 93.))
        self.assertIsNotNone(launch(f))
        self.assertIsNone(launch(replace(f, velocity=(0., -1500., 0.))))

    def test_second_dodge_needs_settled_wheels_a_clear_lane_and_room_to_stop(self):
        f = scene()
        me = replace(f.me, pos=(-680., 1550., 17.), vel=(0., -1920., 0.), yaw=-pi/2)
        mate = Car(2, 0, (2100., -1800., 17.), (0., -800., 0.), -pi/2, 42.)
        ball = (2450., -3200., 93.)
        f = replace(f, me=me, others=(mate,), ball=ball)
        target = support_target(f, 1, mate.id, ball)

        def get(frame, point=target):
            return travel(frame, "defense", intercepts(frame)[me.id], target=point, support=True)

        self.assertIsNotNone(get(f))
        self.assertIsNone(get(f, None))
        self.assertIsNone(get(f, (0., 3500., 0.)))
        self.assertIsNone(get(f, (-680., -1850., 0.)))  # no braking distance
        self.assertIsNone(get(f, (1350., -4400., 0.)))
        for unsafe in (replace(f, others=()), replace(f, me=replace(me, angular=(4., 0., 0.))),
                       replace(f, me=replace(me, vel=(0., -2220., 0.))),
                       replace(f, ball=(-600., 320., 93.)),
                       replace(f, ball=(0., -2500., 93.), velocity=(0., -1800., 0.))):
            self.assertIsNone(get(unsafe))
        crossing = Car(3, 1, (-1680., 320., 17.), (1900., 0., 0.), 0., 60.)
        self.assertIsNone(get(replace(f, others=(mate, crossing))))
        run = get(f)
        air = replace(f, me=replace(me, grounded=False), time=f.time+13/120.)
        self.assertFalse(run.active(replace(air, others=(mate, crossing))))
        # A skipped release must never turn the intended dodge into a held jump.
        self.assertTrue(run.command(f).jump)
        self.assertFalse(run.command(air).jump)
        self.assertTrue(run.command(replace(air, time=f.time+14/120.)).jump)

    def test_two_fresh_dodges_reach_supersonic_on_open_runs_and_defensive_returns(self):
        for size in (1, 2, 3):
            for side in (0, 1):
                for support in ((False, True) if size > 1 else (False,)):
                    with self.subTest(size=size, side=side, support=support):
                        self._run_lane(size, side, support)

    def _run_lane(self, size, side, support):
        sim = Simulation(146, size)
        sim.reset("midfield")
        me = sim._cars[side]
        d = 1-2*side
        direction = -d if support else d
        x = d*(-680 if support else 750)
        me.set_state(rs.CarState(pos=rs.Vec(x, -3600*direction, 17), vel=rs.Vec(0, direction*1400, 0),
                                 rot_mat=rs.Angle(yaw=direction*pi/2).as_rot_mat(), boost=0))
        for i, car in enumerate(sim._cars):
            if i != side:
                car.set_state(rs.CarState(pos=rs.Vec(-3350*d, (i-3)*900*d, 17)))
        if support:
            leader = sim._cars[side+2]
            leader.set_state(rs.CarState(pos=rs.Vec(d*2190, -d*1900, 17)))
        ball = rs.Vec(2450*d, -3200*d, 93) if support else rs.Vec(x, 3850*d, 93)
        sim._arena.ball.set_state(rs.BallState(pos=ball))
        sim._observe()
        commands = [Controls() for _ in sim._cars]
        run = None
        launches, landings = [], []
        # Reconsider the route only at normal motor cadence. Never queue a
        # second flip in advance or grant boost during a reset.
        for tick in range(360):
            f = sim.neural_frame(side)
            self.assertEqual(f.me.boost, 0.)
            if run and not run.active(f):
                self.assertTrue(run.fired and f.me.grounded)
                landings.append(tick)
                run = None
                if len(landings) == 2:
                    break
            if not run and tick % 8 == 0:
                hit = intercepts(f)[f.me.id]
                target = support_target(f, size-1, leader.id, f.ball) if support else None
                run = travel(f, "defense" if support else "pathing", hit, target=target, support=support)
                if run:
                    launches.append(tick)
            commands[side] = run.command(f) if run else Controls(throttle=1.)
            self.assertFalse(commands[side].boost)
            sim._apply(commands)
            sim._arena.step(1)
            sim._observe()
        self.assertEqual((len(launches), len(landings)), (2, 2))
        self.assertLess(landings[0], launches[1])
        self.assertTrue(me.get_state().is_supersonic)
        self.assertGreaterEqual(f.me.vel[1]*direction, rs.RLConst.SUPERSONIC_START_SPEED)
        self.assertLess(abs(f.me.pos[0]-x), 10.)

    def test_actual_fuel_free_dodge_and_landing(self):
        for speed, fuel in ((860., 31.), (1300., 25.), (1100., 0.), (1400., 0.),
                            (1600., 0.), (1775., 0.)):
            sim = Simulation(182)
            sim.reset("midfield")
            car, other = sim._cars
            car.set_state(rs.CarState(pos=rs.Vec(-2300, 800, 17), vel=rs.Vec(speed, 0, 0), boost=fuel))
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
                self.assertEqual(cmd.boost, fuel > 0. and tick < 13)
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
            self.assertGreater(f.me.vel[0]-speed, 575. if fuel else 450.)
            self.assertGreaterEqual(f.me.boost, fuel-4.)
            self.assertLess(abs(f.me.pos[1]-800.), 5.)
