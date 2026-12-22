"""Physics measurements must distinguish two executions of the same skill."""
from dataclasses import replace
from math import isfinite, pi, radians
from random import Random
import unittest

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

    def test_receiver_lead_does_not_switch_to_covering_teammate(self):
        frame = start()
        partner = replace(frame.me, id=3, pos=(0, 1200, 17), vel=(200, 0, 0))
        cover = replace(partner, id=5, pos=(0, -3100, 17), vel=(0, 0, 0))
        before = replace(frame, others=(*frame.others, partner, cover))
        hit = replace(before, time=1/15, touched=True, velocity=(200, 900, 0))
        self.assertEqual(measure("joint_pass", before, hit), 0.)
        self.assertGreater(measure("joint_pass", before, replace(hit, velocity=(0, 900, 0))), 10)
        self.assertGreater(measure("joint_pass", before, replace(hit, velocity=(0, -900, 0))), 150)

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
                            ("double_touch", 0), ("horse_dash", 0), ("boost", 0), ("small_pads", 0),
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
