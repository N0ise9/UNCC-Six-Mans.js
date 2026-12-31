"""Contact timing and practice restarts using live RocketSim physics."""
from collections import deque
from dataclasses import replace
from math import dist, pi
from pathlib import Path
import pickle
import unittest

from arena import Car, Controls, Frame
from match_contact import contain, crossing, launch
from match_rehearsal import Capture, attempts, empty, record
from match_rollout import play
from match_skills import _close_contact
from neural_intercept import intercepts
from simulation import Simulation, rs


def approach():
    me = Car(0, 0, (0., -500., 17.), (0., 1400., 0.), pi/2, 0.)
    return Frame(10., me, (), (0., 0., 232.), (0., 0., 0.), flip_available=True)


class Timing(unittest.TestCase):
    def test_reject_crossing_miss_maintain_forecast(self):
        f = approach()
        f = replace(f, me=replace(f.me, pos=(0., -900., 17.), boost=25.),
                    ball=(0., 0., 93.), velocity=(1000., 0., 0.))
        hit = intercepts(f)[0]
        self.assertIsNone(crossing(f))
        self.assertEqual(_close_contact(f, hit, True), hit.point)
        self.assertNotEqual(_close_contact(f, hit), hit.point)

    def test_launch_only_with_reachable_bumper_and_jump(self):
        f = approach()
        hit = intercepts(f)[0]
        jump = launch(f, "challenge", hit, None, 0.)
        self.assertIsNotNone(jump)
        self.assertTrue(jump.command(f).jump)
        airborne = replace(f, me=replace(f.me, grounded=False))
        self.assertFalse(jump.command(replace(airborne, time=f.time+jump.hold/120)).jump)
        # A deflection behind the car must not spend the second press.
        late = replace(airborne, time=f.time+jump.second/120, ball=(0., -720., 160.))
        self.assertFalse(jump.command(late).jump)
        self.assertFalse(jump.active(replace(airborne, kickoff=True)))
        for bad in (replace(f, flip_available=False), replace(f, touched=True),
                    replace(f, kickoff=True), replace(f, ball=(0., 0., 675.)), airborne,
                    replace(f, me=replace(f.me, angular=(0., 0., 4.)))):
            self.assertIsNone(launch(bad, "challenge", hit, None, 0.))
        for key in ("positioning", "boost", "defense", "fake_challenge"):
            self.assertIsNone(launch(f, key, hit, None, 0.))

    def test_no_intercept_is_not_a_race_into_our_net(self):
        f = approach()
        hit = intercepts(f)[0]
        timeout = replace(hit, time=3., point=(0., -5250., 94.))
        self.assertIsNone(contain(f, hit, timeout))
        self.assertIsNone(contain(f, timeout, hit))
        self.assertGreater(contain(f, timeout, timeout)[1], -2000.)

    def test_bounce_clearance_at_120_hz_without_boost(self):
        for height in (160., 200., 240., 285., 315.):
            sim = Simulation(244)
            sim.reset("midfield")
            car, rival = sim._cars
            car.set_state(rs.CarState(pos=rs.Vec(0, 0, 17), vel=rs.Vec(1400, 0, 0), boost=0))
            rival.set_state(rs.CarState(pos=rs.Vec(2200, 3200, 17)))
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(837, 0, height+81.25)))
            sim._observe()
            seq = None
            for tick in range(96):
                f = sim.neural_frame(0)
                if tick % 8 == 0 and seq is None:
                    hits = intercepts(f)
                    seq = launch(f, "challenge", hits[car.id], hits[rival.id], 0.)
                cmd = seq.command(f) if seq and seq.active(f) else Controls(1.)
                sim._apply([cmd, Controls()])
                sim._arena.step(1)
                sim._observe()
                if sim.frame(0).touched:
                    break
            self.assertIsNotNone(seq)
            self.assertTrue(sim.frame(0).touched, height)
            self.assertGreater(sim.frame(0).velocity[0], 500., height)


class Rehearsal(unittest.TestCase):
    def test_restore_earlier_state_without_scripts_or_stale_contact(self):
        for size in (1, 2, 3):
            sim = Simulation(88, size)
            sim.reset("midfield")
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 100, 320), vel=rs.Vec(140, 300, 200)))
            sim._cars[1].set_state(rs.CarState(pos=rs.Vec(0, 1700, 17), boost=38))
            sim._observe()
            prior = [sim.neural_frame(i) for i in range(2*size)]
            capture = Capture(1)
            capture.observe(sim, prior, 30)
            capture.select(0, 38)
            self.assertFalse(capture.pending)
            capture.select(0, 45)
            capture.select(0, 46)
            self.assertEqual(len(capture.pending), 1)
            scene = pickle.loads(pickle.dumps(capture.pending[0]))
            sim.reset("kickoff")
            scene.restore(sim)
            for i, old in enumerate(prior):
                f = sim.neural_frame(i)
                # RocketSim converts field units to internal physics units and back.
                for a, b in ((f.me.pos, old.me.pos), (f.me.vel, old.me.vel),
                             (f.ball, old.ball), (f.velocity, old.velocity)):
                    self.assertLess(dist(a, b), .001)
                self.assertEqual((f.me.boost, f.pads), (old.me.boost, old.pads))
                self.assertFalse(f.touched or f.kickoff)
            bank = deque([scene]*5)
            jobs = attempts(Path(), ["frozen", "current"], size, 99, bank, 3)
            self.assertEqual(len(bank), 2)
            self.assertEqual(len({j[6] for j in jobs}), 3)
            self.assertTrue(all(j[4] == 1 and j[-1] and j[7] == 4 for j in jobs))
            with self.assertRaises(ValueError):
                play(Path(), (), "rush", size, 1, scene, 14, 4, False)
            capture.observe(sim, [replace(f, kickoff=True) for f in prior], 32)
            self.assertFalse(capture.history)

    def test_attempts_have_distinct_outcomes(self):
        stats = empty()
        record(stats, [dict(counts={"openTouches": 3, "shots": 2, "saves": 1}),
                       dict(counts={"goalsFor": 1})])
        self.assertEqual(stats, dict(attempts=2, touches=1, shots=1, retained=0, pressureWins=0, saves=1))
