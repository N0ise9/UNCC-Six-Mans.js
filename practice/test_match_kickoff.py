"""Phase 2 runups use learned responses, the same way on either team."""
from dataclasses import astuple, replace
from math import cos, sin
import unittest

import numpy as np

from academy_kickoff import kickoff_action
from arena import Car, Controls, Frame
from neural_kickoff import spawn_role
import match_skills as skills
from simulation import Simulation


def motor():
    slot = skills.Skills.__new__(skills.Skills)
    slot.rows = dict.fromkeys(range(len(skills.ORDER)), np.zeros(1, dtype=skills._LAYOUT)[0])
    slot.reset()
    return slot


def record(seed):
    """Create a small, local calibration from the Academy proposal."""
    sim = Simulation(seed, 1)
    sim.reset("kickoff")
    start = sim.frame(0)
    slot = motor()
    w = slot.rows[skills._INDEX["kickoff"]]
    for step in range(42):
        f = sim.frame(0)
        if not f.kickoff:
            break
        a = kickoff_action(f, start, step)
        w["opening.counts"][0, step] = 4
        pose = w["opening.poses"][0, step]
        pose[:2] = np.array(f.me.pos[:2])/50
        pose[6:8] = cos(f.me.yaw), sin(f.me.yaw)
        response = w["opening.responses"][0, step]
        response[:] = astuple(a)
        response[:5] += 1.
        sim.step_neural(a, Controls())
    return slot


class Kickoffs(unittest.TestCase):
    def test_physics_clock_overrides_lan_window_offset_for_all_five_spawns(self):
        seen = set()
        for seed in (0, 1, 2, 5, 6):
            motor = record(seed)
            for side in (0, 1):
                with self.subTest(seed=seed, side=side):
                    motor.reset()
                    sim = Simulation(seed, 1)
                    sim.reset("kickoff")
                    start = sim.frame(side)
                    d = start.me.direction
                    x = round(start.me.pos[0]*d)
                    seen.add(x)
                    limit = 235 if abs(x) > 1000 else 270 if x else 310
                    for tick in range(0, limit, 2):
                        f = sim.frame(side)
                        if not f.kickoff:
                            break
                        # Orange's first observation falls partway through
                        # a 15 Hz decision window. Its jump must not move.
                        if tick == 0 or (tick + side*4) % 8 == 0:
                            a = motor.act(f, "pathing", possession=True)
                        else:
                            a = motor.refine(f)
                        self.assertIsNotNone(motor.runup, tick)
                        sim.step(*((a, Controls()) if side == 0 else (Controls(), a)))
                    self.assertIn(side, sim.opening_hits)
                    self.assertLessEqual(sim.opening_hits[side]-sim._start, limit)
                    self.assertGreater(sim.frame(side).velocity[1]*d, 1700)
                    self.assertEqual(motor.refine(sim.frame(side)), Controls())
                    self.assertIsNone(motor.runup)
        self.assertEqual(seen, {-2048, -256, 0, 256, 2048})

    def test_late_first_packet_preserves_closest_then_team_left(self):
        for team in (0, 1):
            d = 1-2*team
            for x, y in ((2048, -2560), (256, -3840)):
                left = Car(5, team, (x*d, y*d, 17), (0, 0, 0), 0., 33.)
                right = replace(left, id=1, pos=(-x*d, (y+27)*d, 17))
                rear = replace(left, id=2, pos=(0, -4608*d, 17))
                team_cars = (left, right, rear)
                for i, car in enumerate(team_cars):
                    others = tuple(c for c in team_cars if c != car)
                    f = Frame(.1, car, others, (0, 0, 93), (0, 0, 0), kickoff=True)
                    self.assertEqual(spawn_role(f), i)

    def test_preassigned_role_and_immediate_handoff_for_every_seat(self):
        sim = Simulation(5, 1)
        sim.reset("kickoff")
        f = sim.frame(0)
        m = record(5)
        for role in (0, 1, 2):
            m.reset()
            m.act(f, "kickoff", opening=role, possession=True)
            self.assertEqual(m.key, ("kickoff", "positioning", "defense")[role])
            self.assertEqual(m.runup is not None, role == 0)
            # Rival touched first; the local kickoff flag is still true.
            moved = replace(f, velocity=(0., -1300., 0.), time=1/120)
            self.assertEqual(m.refine(moved), Controls())
            self.assertIsNone(m.kickoff)
            self.assertIsNone(m.runup)
            self.assertIsNone(m.tracking)
            m.act(replace(moved, kickoff=False, time=1/15), "pathing", possession=True)
            self.assertEqual(m.key, "pathing")

    def test_requires_calibration_and_cancels_on_a_bump(self):
        sim = Simulation(5, 1)
        sim.reset("kickoff")
        f = sim.frame(0)
        m = record(5)
        m.act(f, "kickoff", possession=False)
        self.assertIsNone(m.runup)
        m.reset()
        m.act(f, "kickoff", possession=True)
        bumped = replace(f, me=replace(f.me, pos=(1000., -2500., 20.)), time=1/120)
        self.assertEqual(m.refine(bumped), Controls())
        self.assertIsNone(m.runup)
        m.reset()
        m.rows[skills._INDEX["kickoff"]]["opening.counts"][:] = 2
        m.act(f, "kickoff", possession=True)
        self.assertIsNone(m.runup)


if __name__ == "__main__":
    unittest.main()
