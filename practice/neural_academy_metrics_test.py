"""Physics measurements must distinguish two executions of the same skill."""
from dataclasses import replace
from math import isfinite, pi, radians
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

import RocketSim as rs

from academy_metrics import METRICS, Precision
from arena import Car, Controls, Frame
from neural_drills import Attempt, MODULES
from neural_watch import SKILLS
from simulation import Simulation


def start(team=0):
    d = 1 if team == 0 else -1
    me = Car(1, team, (0, -200*d, 17), (0, 900*d, 0), pi/2*d, 60)
    keeper = Car(2, 1-team, (-510, 4700*d, 17), (0, 0, 0), -pi/2*d, 50)
    return Frame(0., me, (keeper,), (0, 0, 93), (0, 0, 0), flip_available=True)


def measure(skill, before, after, action=Controls(throttle=1)):
    metric = Precision(skill, before)
    metric.observe(before, after, action)
    return metric.error()


class AcademyMetricTests(unittest.TestCase):
    def test_complete_catalog_and_no_perfect_unobserved_technique(self):
        self.assertEqual(set(METRICS), set(SKILLS))
        with self.assertRaises(ValueError):
            Precision("unknown", start())
        for skill, (description, unit, initial) in METRICS.items():
            with self.subTest(skill=skill):
                self.assertTrue(description.strip() and unit.strip() and isfinite(initial) and initial > 8)
                self.assertGreater(Precision(skill, start()).error(), initial)

    def test_aim_mirrors_team_and_uses_open_side_and_real_goal_crossing(self):
        for team in (0, 1):
            before = start(team)
            d = before.me.direction
            aimed = replace(before, time=1/15, touched=True, velocity=(0, 1200*d, 0))
            wide = replace(aimed, velocity=(600, 1200*d, 0))
            backward = replace(aimed, velocity=(0, -1200*d, 0))
            self.assertEqual(measure("aerial", before, aimed), 0.)
            self.assertGreater(measure("aerial", before, wide), 20)
            self.assertEqual(measure("aerial", before, backward), 180.)
            goal = replace(aimed, ball=(0, d*5200, 93))
            self.assertEqual(measure("doomsee", before, goal), 0.)
            wall = replace(aimed, ball=(3900, 1220*d, 530), velocity=(-1200, d*1200, 0))
            self.assertAlmostEqual(measure("wall", before, wall), 0., places=5)
            self.assertLess(measure("direction", before, wide), measure("direction", before, aimed))
            self.assertLess(measure("corner_clear", before, aimed), measure("corner_clear", before, wide))
            for side in (-1, 1):
                metric = Precision("placement", before)
                hit = replace(aimed, ball=(500*side, 5020*d, 93))
                goal = replace(hit, time=2/15, ball=(600*side, 5220*d, 93), touched=False)
                metric.observe(before, hit, Controls(throttle=1))
                self.assertGreater(metric.error(), 300)
                metric.observe(hit, goal, Controls())
                self.assertEqual(metric.error(), 0 if side == 1 else 1100)

    def test_pad_line_and_productive_boost(self):
        before = replace(start(), pads=((0, 0, False, 0),))
        after = replace(before, time=1/15, touched=True, pads=((0, 0, False, 4.),),
                        me=replace(before.me, pos=(0, -100, 17), boost=70))
        self.assertEqual(measure("small_pads", before, after), 0.)
        skew = replace(after, me=replace(after.me, pos=(30, -100, 17)))
        self.assertGreater(measure("small_pads", before, skew), 50)
        # Even if the boost gauge rises on pickup, sideways burn is wasted.
        self.assertAlmostEqual(measure("boost", before, after, Controls(boost=True)), 0.)
        turned = replace(before, me=replace(before.me, yaw=0))
        self.assertGreater(measure("boost", turned, after, Controls(boost=True)), 2.)

    def test_prior_pad_cannot_supply_the_final_line_measurement(self):
        for team in (0, 1):
            d = start(team).me.direction
            before = replace(start(team), pads=((0, 0, False, 0), (0, 1024*d, False, 0)))
            first = replace(before, time=1/15, pads=((0, 0, False, 4.), (0, 1024*d, False, 0)),
                            me=replace(before.me, pos=(0, -100*d, 17), boost=72))
            metric = Precision("small_pads", before, final_pad_y=1024*d)
            metric.observe(before, first, Controls(1.))
            self.assertGreater(metric.error(), 160.)
            approach = replace(first, time=1., me=replace(first.me, pos=(4, 824*d, 17)))
            finish = replace(approach, time=1+1/15, pads=((0, 0, False, 3.), (0, 1024*d, False, 4.)),
                             me=replace(first.me, pos=(4, 924*d, 17), boost=84))
            metric.observe(approach, finish, Controls(1.))
            self.assertEqual(metric.error(), 4.)

    def test_kickoff_measures_the_opening_hit_even_if_there_is_a_second_touch(self):
        for team in (0, 1):
            entry = replace(start(team), kickoff=True)
            hit = replace(entry, time=2., kickoff=False, touched=True, velocity=(900, 0, 0))
            reply = replace(hit, time=2.2, velocity=(0, 900*entry.me.direction, 0))
            metric = Precision("kickoff", entry)
            metric.observe(entry, hit, Controls(1.))
            metric.observe(hit, reply, Controls(1.))
            self.assertAlmostEqual(metric.error(), 90.)

    def test_receiver_lead_does_not_switch_to_covering_teammate(self):
        frame = start()
        partner = replace(frame.me, id=3, pos=(0, 1200, 17), vel=(200, 0, 0))
        cover = replace(partner, id=5, pos=(0, -3100, 17), vel=(0, 0, 0))
        before = replace(frame, others=(*frame.others, partner, cover))
        hit = replace(before, time=1/15, touched=True, velocity=(200, 900, 0))
        self.assertEqual(measure("joint_pass", before, hit), 0.)
        self.assertGreater(measure("joint_pass", before, replace(hit, velocity=(0, 900, 0))), 10)
        self.assertGreater(measure("joint_pass", before, replace(hit, velocity=(0, -900, 0))), 150)

    def test_pass_measures_assigned_receiver_even_when_cover_is_closer(self):
        frame = start()
        receiver = replace(frame.me, id=5, pos=(1200, 0, 17), vel=(0, 0, 0))
        cover = replace(receiver, id=3, pos=(0, 1100, 17))
        before = replace(frame, others=(*frame.others, cover, receiver))
        for skill in ("joint_pass", "pass_play"):
            with self.assertRaises(ValueError):
                Precision(skill, before, receiver_id=frame.others[0].id)
            for velocity, error in (((900, 0, 0), 0.), ((0, 900, 0), 90.)):
                metric = Precision(skill, before, receiver_id=receiver.id)
                hit = replace(before, time=1/15, touched=True, velocity=velocity)
                metric.observe(before, hit, Controls())
                self.assertAlmostEqual(metric.error(), error)

    def test_carry_error_uses_real_car_axis_even_while_banked(self):
        for team in (0, 1):
            before = start(team)
            for pitch, roll in ((0., 0.), (.53, -.42), (1.56, .58), (0., pi/2)):
                me = replace(before.me, yaw=.8 * before.me.direction, pitch=pitch, roll=roll,
                             pos=(115, 0, 550), grounded=False)
                axes = rs.Angle(yaw=me.yaw, pitch=pitch, roll=roll).as_rot_mat()
                for offset in (0., -3., 54.):
                    ball = tuple(p + 110 * up + 45 * fwd + offset * side for p, up, fwd, side in
                                 zip(me.pos, axes.up.as_tuple(), axes.forward.as_tuple(), axes.right.as_tuple()))
                    after = replace(before, time=1/15, me=me, ball=ball, touched=True)
                    for skill in ("air_dribble", "ground_air", "ground_dribble", "catch", "bounce_dribble"):
                        self.assertAlmostEqual(measure(skill, before, after), abs(offset), places=4)

    def test_setup_touch_cannot_earn_finish_precision(self):
        for team in (0, 1):
            initial = start(team)
            d = initial.me.direction
            ball = (0, 4980*d, 900)
            near = replace(initial.me, pos=(0, 4860*d, 850), grounded=False)
            far = replace(near, pos=(0, 4770*d, 850))
            for skill, setups in (("backboard", 0), ("double_touch", 1), ("triple_touch", 2),
                                  ("quad_touch", 3), ("ceiling_musty_double", 1), ("chip_shoot", 1)):
                metric = Precision(skill, initial)
                before = replace(initial, ball=ball, me=far, velocity=(0, 1300*d, 0))
                for _ in range(setups):
                    approach = replace(before, time=before.time+1/15, touched=False, me=far)
                    setup = replace(approach, time=approach.time+1/15, touched=True, me=near)
                    held = replace(setup, time=setup.time+1/15)
                    metric.observe(before, approach, Controls())
                    metric.observe(approach, setup, Controls())
                    metric.observe(setup, held, Controls())
                    self.assertGreater(metric.error(), METRICS[skill][2])
                    before = held
                rebound = replace(before, time=before.time+1/15, me=far, touched=False,
                                  velocity=(0, -800*d if skill != "chip_shoot" else 900*d, 0))
                finish = replace(rebound, time=rebound.time+1/15, me=near, touched=True, velocity=(0, 900*d, 0))
                metric.observe(before, rebound, Controls())
                self.assertGreater(metric.error(), METRICS[skill][2])
                metric.observe(rebound, finish, Controls())
                self.assertEqual(metric.error(), 0.)

    def test_reaction_starts_after_the_deflection_and_freezes_at_first_response(self):
        first = start()
        cue = replace(first, time=1/15, velocity=(500, 0, 0))
        metric = Precision("reaction", first)
        metric.observe(first, cue, Controls(steer=-1))
        unchanged = replace(cue, time=2/15)
        metric.observe(cue, unchanged, Controls(steer=-1))
        self.assertGreater(metric.error(), 10)  # The input was already held.
        metric = Precision("reaction", first)
        metric.observe(first, cue, Controls())
        metric.observe(cue, unchanged, Controls())
        metric.observe(unchanged, replace(cue, time=3/15), Controls(steer=-1))
        self.assertAlmostEqual(metric.error(), 1.)

    def test_wheel_precision_precedes_the_impulse_and_does_not_change_the_play(self):
        from academy_episode import episode
        step = Simulation.step_neural
        def ordinary(sim, *controls, **options):
            options.pop("reset_contact", None)
            return step(sim, *controls, **options)
        for skill, seed in (("flip_reset", 0), ("pancake", 0), ("chain_reset", 3)):
            with self.subTest(skill=skill):
                args = (skill, 1, seed, .1)
                with patch.object(Simulation, "step_neural", ordinary):
                    baseline = episode(*args)
                measured = episode(*args)
                self.assertTrue(measured["success"])
                for key in ("states", "actions", "success", "seconds", "progress"):
                    np.testing.assert_array_equal(measured[key], baseline[key])
                if skill == "flip_reset":
                    self.assertGreater(baseline["error"], 8.)
                    self.assertLess(measured["error"], 2.)

    def test_challenge_tracks_the_exit_after_both_touches(self):
        initial = start()
        for first in (True, False):
            metric = Precision("challenge", initial)
            setup = replace(initial, time=1/15, touched=first, velocity=(0., 850., 0.))
            exit_hit = replace(initial, time=2/15, touched=not first, velocity=(500.*3**.5, 500., 0.))
            metric.observe(initial, setup, Controls(), rival_touched=not first)
            self.assertGreater(metric.error(), 65.)
            metric.observe(setup, exit_hit, Controls(), rival_touched=first)
            self.assertAlmostEqual(metric.error(), 0., places=5)
            metric.observe(exit_hit, replace(setup, time=3/15, touched=False), Controls())
            self.assertAlmostEqual(metric.error(), 0., places=5)

    def test_flick_uses_wrapped_pre_dodge_heading_and_not_impact_spin(self):
        frame = start()
        before = replace(frame, me=replace(frame.me, yaw=radians(170)))
        airborne = replace(before, time=1/15, me=replace(before.me, grounded=False, yaw=radians(-145)))
        hit = replace(airborne, time=2/15, flip_available=False, touched=True,
                      me=replace(airborne.me, yaw=radians(12)))
        for skill, expected in (("flick_45", 0.), ("flick_90", 45.)):
            metric = Precision(skill, before)
            metric.observe(before, airborne, Controls(jump=True))
            metric.observe(airborne, hit, Controls(jump=True))
            self.assertAlmostEqual(metric.error(), expected)

    def test_timing_and_balance_on_actual_completed_maneuvers(self):
        sim = Simulation(61)
        for skill, seed in (("stall", 0), ("corner_clear", 0), ("flip_reset", 0), ("pancake", 0),
                            ("double_touch", 0), ("triple_touch", 0), ("quad_touch", 0), ("backboard", 11),
                            ("ceiling_musty_double", 0), ("chip_shoot", 0),
                            ("horse_dash", 0), ("boost", 0), ("small_pads", 0),
                            ("powerslide", 2), ("air_bump", 3), ("chain_reset", 20)):
            with self.subTest(skill=skill):
                sim.fresh_cars()
                module = MODULES[skill]
                rng = Random(seed)
                drill = Attempt(module.reset(sim, 1, 0, skill, rng, 0.), skill)
                before = sim.neural_frame(0)
                metric = Precision(skill, before)
                for tick, action in enumerate(module.demonstration(skill, before, rng)):
                    commands = [action(before) if callable(action) else action, Controls()]
                    if drill.override:
                        drill.override(sim, commands, tick)
                    goal = sim.step_neural(*commands)
                    after = sim.neural_frame(0)
                    metric.observe(before, after, commands[0])
                    _, success = drill.step(sim, before, after, commands[0], goal)
                    if goal or success or drill.finished:
                        break
                    before = after
                self.assertTrue(success)
                self.assertGreater(metric.error(), 0.)
                self.assertLess(metric.error(), METRICS[skill][2])
                if skill in ("stall", "boost", "air_bump", "double_touch"):
                    self.assertLess(metric.error(), 2.)
