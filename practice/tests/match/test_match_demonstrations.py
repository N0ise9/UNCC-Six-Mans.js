"""Opponent demonstrations use only pre-command observations and clean outcomes."""
from dataclasses import replace
from math import pi
from unittest import TestCase

import numpy as np

from arena import Car, Controls, Frame
from match_context import Context
from match_demonstrations import Demonstrations, LIMITS
from match_policy import INDEX, read


def scene(tick, y, vy=0., *, side=0, x=0., vx=0., me=None, other=None, mate=None,
          touches=(), boost=24., pads=(), kickoff=False, scores=(0, 0)):
    d = 1-2*side
    if me is None:
        me = (x, y-150., 1200.)
    if other is None:
        other = (2800., 3100., 0.)
    positions = [me, other] if mate is None else [me, other, mate, (-1700., 1700., 0.)]
    cars = [None]*len(positions)
    for i, (cx, cy, velocity) in enumerate(positions):
        j = i ^ side
        cars[j] = Car(j+1, j%2, (cx*d, cy*d, 17.), (0., d*velocity, 0.),
                      (1-2*(j%2))*pi/2, boost if i==0 else 60.)
    return [Frame(tick/15., c, tuple(r for r in cars if c!=r), (x*d, y*d, 93.),
                  (vx*d, vy*d, 0.), scores, j in touches, kickoff, pads=pads)
            for j, c in enumerate(cars)]


def step(observer, t, before, after, action=Controls(throttle=1.)):
    controls = [Controls() for _ in before]
    controls[observer.side] = action
    observer.step(t, before, after, controls)


class Examples(TestCase):
    def test_open_shot_on_both_sides_has_only_causal_state(self):
        for side in (0, 1):
            d = Demonstrations(side)
            reference = Context()
            states = {}
            previous = last = None
            for t in range(18):
                action = Controls(1., t/20, boost=t%2==1)
                f = scene(t, 2300., side=side, me=(0., 2150.-80*(17-t), 1200.))
                states[t] = (f[side], reference.observe(f[side], previous), last, action)
                after = (scene(t+1, 2390., 2200., side=side, touches=(side,)) if t==17
                         else scene(t+1, 2300., side=side))
                step(d, t, f, after, action)
                previous, last = action, f[side]
            self.assertEqual(d.finish(), [])
            step(d, 18, after, scene(19, 2700., 2210., side=side))
            samples = d.finish()
            self.assertGreaterEqual(len(samples), 3)
            for f, key, kind, raw, command, role, prior, pad in samples:
                old, causal, earlier, chosen = states[round(f.time*15)]
                self.assertIs(f, old)
                self.assertIs(command, chosen)
                self.assertIs(prior, earlier)
                np.testing.assert_array_equal(raw, causal)
                self.assertIsNone(role)
                self.assertIsNone(pad)
                self.assertEqual(kind, "shot")
                self.assertGreater(read(f, context=raw).bias[INDEX[key]], -100)

    def test_no_sample_for_kickoff_crowd_graze_or_deflection(self):
        for kickoff, contacts, vy, changed in ((True,(0,),2000.,False), (False,(0,1),2000.,False),
                                                (False,(0,),60.,False), (False,(0,),2000.,True),
                                                (False,(1,),2000.,False)):
            d = Demonstrations(0)
            hit = scene(1, 2090., vy, touches=contacts)
            step(d, 0, scene(0, 2000., kickoff=kickoff), hit)
            step(d, 1, hit, scene(2, 2500., vy, vx=3000. if changed else 0.))
            self.assertFalse(d.finish())

    def test_directed_pass_credits_passer_and_remembers_assignment(self):
        for side in (0, 1):
            d = Demonstrations(side)
            mate = (920., 1000., 0.)
            step(d, 0, scene(0, 1000., side=side, mate=mate),
                 scene(1, 1000., side=side, mate=mate, x=65., vx=1400., touches=(side,)))
            for t in range(1, 10):
                opts = dict(side=side, me=(0., 900., 0.), mate=mate)
                step(d, t, scene(t, 1000., x=90.*t, vx=1400., **opts),
                     scene(t+1, 1000., x=90.*(t+1), vx=1400. if t<9 else 0.,
                           touches=() if t<9 else (side+2,), **opts))
            samples = d.finish()
            self.assertEqual(len(samples), 1)
            f, skill, event, _, _, role, _, _ = samples[0]
            self.assertEqual((f.me.team, skill, event, role.rank), (side, "pass_play", "pass", 0))

    def test_verified_save_and_retained_dribble(self):
        for event in ("save", "control"):
            d = Demonstrations(0)
            start = -3650. if event=="save" else 500.
            step(d, 0, scene(0, start, -1600. if event=="save" else 0.),
                 scene(1, start+50., 900., touches=(0,)))
            for t in range(1, 9):
                step(d, t, scene(t, start+t*60., 900.), scene(t+1, start+(t+1)*60., 900.))
            self.assertEqual([row[2] for row in d.finish()], [event])

    def test_pressure_requires_an_active_race_and_follow_through(self):
        for scenario in ("advance", "idle", "lost", "no opponent", "static ball"):
            d = Demonstrations(0)
            other = None if scenario=="no opponent" else (2450., 1620., -800.)
            for t in range(14):
                move = 1500. if scenario!="idle" else 0.
                me = (1850., 850.-max(0,8-t)*move/15, move)
                gain = 0. if scenario=="static ball" else 70.
                before = scene(t, 1000.+gain*max(0,t-8), 0. if t<=8 else 1050.,
                               me=me, other=other, x=1850.)
                touches = (0,) if t==8 else ((1,) if t==11 and scenario=="lost" else ())
                step(d, t, before, scene(t+1,1000.+gain*max(0,t-7),0. if t<8 else 1050.,
                                          me=me, other=other, x=1850., touches=touches))
            rows = [x for x in d.finish() if x[2]=="pressure"]
            self.assertEqual(bool(rows), scenario=="advance", scenario)
            self.assertTrue(all(x[0].time<8/15 for x in rows))

    def test_pad_route_verified_against_position_and_gain(self):
        for big in (False, True):
            for reaches, gain in ((False, True), (True, False), (True, True)):
                d = Demonstrations(0)
                xy = (0., 510.)
                pads = ((*xy, big, 0.),)
                for t in range(5):
                    x = 0. if reaches else 520.
                    step(d, t, scene(t, 2700., me=(x, t*100., 1500.), pads=pads),
                         scene(t+1, 2700., me=(x, (t+1)*100., 1500.), pads=pads,
                               boost=(100. if big else 36.) if gain and t==4 else 24.))
                rows = d.finish()
                self.assertEqual(bool(rows), reaches and gain)
                for row in rows:
                    self.assertEqual(row[1:3], ("boost" if big else "small_pads", "boost"))
                    self.assertEqual(row[-1], xy)

    def test_history_cut_and_bounded_output(self):
        for reason in ("gap", "demo", "restart"):
            d = Demonstrations(0)
            hit = scene(1, 2600., 2000., touches=(0,))
            step(d, 0, scene(0, 2520.), hit)
            second = scene(2, 2940., 2000.)
            if reason=="demo":
                second[0] = replace(second[0], me=replace(second[0].me, demolished=True))
            if reason=="restart":
                hit[0] = replace(hit[0], kickoff=True)
            step(d, 1 if reason!="gap" else 6, hit, second)
            self.assertFalse(d.finish())
        for t in range(500):
            step(d, t, scene(t, 5080.), scene(t+1, 5220., 1800., touches=(0,), scores=(1,0)))
        self.assertEqual(len(d.finish()), LIMITS["shot"])
        self.assertLessEqual(len(d.finish()), 96)

    def test_rocketsim_real_shot_and_kickoff_boundaries(self):
        import RocketSim as rs
        from simulation import Simulation
        for y in (0, 2450):
            sim = Simulation(192, 1, reference=True)
            sim.reset("attack" if y else "kickoff")
            sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(0., y, 93.)))
            sim._cars[0].set_state(rs.CarState(
                pos=rs.Vec(0., y-1420., 17.), vel=rs.Vec(0., 1350., 0.),
                rot_mat=rs.Angle(yaw=pi/2).as_rot_mat()))
            sim._cars[1].set_state(rs.CarState(pos=rs.Vec(2950., 0., 17.)))
            sim._observe()
            observer = Demonstrations(0)
            commands = [Controls(throttle=1.), Controls()]
            for t in range(75):
                before = [sim.neural_frame(i) for i in range(2)]
                goal = sim.step_neural(*commands)
                after = [sim.frame(i) for i in range(2)]
                observer.step(t, before, after, commands)
                if goal:
                    break
            self.assertTrue(goal)
            examples = observer.finish()
            self.assertEqual(bool(examples), bool(y))
            self.assertTrue(all(ex[2]=="shot" and ex[0].velocity[1]<50 for ex in examples))
