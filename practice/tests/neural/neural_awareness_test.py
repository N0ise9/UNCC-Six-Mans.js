"""Exercise each objective with real 120 Hz collisions and 15 Hz controls."""
from math import dist
from random import Random
import sys
import unittest

from arena import Controls
from neural_awareness import SKILLS, _aim, demonstration, reset
from simulation import Simulation


def driver(skill, drill, frame, tick):
    """Simple examples for fixed test starts, never used for training."""
    me, ball, vel = frame.me, frame.ball, frame.velocity

    def steer(x, y):
        angle = _aim(me, x - me.pos[0], y - me.pos[1])
        return max(-1., min(1., 2.8 * angle - .2 * me.angular[2]))

    if skill == "demo":
        target = min((c for c in frame.others if c.team != me.team), key=lambda c: dist(c.pos, me.pos))
        return Controls(1., steer(target.pos[0] + .25 * target.vel[0], target.pos[1] + .25 * target.vel[1]), boost=True)
    if skill == "avoid_demo":
        if drill.response is None or not me.grounded:
            return Controls(.35, jump=7 <= tick <= 10)
        return Controls(1., steer(*ball[:2]))
    if skill == "fake":
        return Controls(-1. if drill.cue is not None and frame.time - drill.cue < .26 else 1.)
    if skill == "reaction":
        if drill.cue is None:
            return Controls(.25)
        lead = dist(me.pos, ball) / 2100
        return Controls(1., steer(ball[0] + lead * vel[0], ball[1] + lead * vel[1]),
                        jump=dist(me.pos, ball) < 660)
    if skill == "trajectory":
        if drill.cue is None:
            side = 1 if ball[0] > 0 else -1
            return Controls(.65, steer(side * 3260, ball[1] - .6 * me.direction * 950))
        return Controls(1., steer(ball[0] + .3 * vel[0], ball[1] + .3 * vel[1]))
    return Controls(.65, steer(ball[0] + .5 * vel[0], ball[1]))


class AwarenessTests(unittest.TestCase):
    def play(self, sim, slot, skill, level, override=None, seed=5):
        rng = Random(seed)
        drill = reset(sim, len(sim._cars) // 2, slot, skill, rng, level)
        total = 0.
        for tick in range(90):
            before = sim.frame(slot)
            command = override(before, tick) if callable(override) else override or driver(skill, drill, before, tick)
            controls = [Controls()] * len(sim._cars)
            controls[slot] = command
            original = controls.copy()
            drill.override(sim, controls, tick)
            self.assertEqual(controls[slot % 2::2], original[slot % 2::2])
            goal = sim.step_neural(*controls)
            after = sim.frame(slot)
            reward, success = drill.step(sim, before, after, command, goal or tick == 89)
            total += reward
            if drill.failed or success:
                self.assertEqual(drill.step(sim, before, after, command, True), (0., success))
                break
        self.assertLessEqual(total, 1.1)
        self.assertEqual(total > 0., success)
        return success

    def test_all_objectives_possible_in_both_directions(self):
        for size in (1, 2, 3):
            sim = Simulation(17, size)
            for slot in (2 * size - 2, 2 * size - 1):
                for skill in SKILLS:
                    with self.subTest(size=size, slot=slot, skill=skill):
                        self.assertTrue(self.play(sim, slot, skill, 0.))

    def test_unresponsive_controls_never_succeed(self):
        sim = Simulation(3)
        for level in (0., .5, 1.):
            for skill in SKILLS:
                for fixed in (Controls(), Controls(1.), Controls(1., boost=True), Controls(1., jump=True)):
                    with self.subTest(level=level, skill=skill, controls=fixed):
                        self.assertFalse(self.play(sim, 1, skill, level, fixed))

    def test_academy_instructor_reads_varied_rebounds_deflections_and_approaches(self):
        from academy_episode import episode
        for skill in ("trajectory", "reaction", "fake"):
            for difficulty in (.18, .85):
                with self.subTest(skill=skill, difficulty=difficulty):
                    rows = [episode(skill, seed % 3 + 1, seed, difficulty) for seed in range(35, 41)]
                    self.assertTrue(all(row["success"] for row in rows))
                    if skill == "reaction":
                        # The validator measures actual deflection to first
                        # steering response, excluding the input in flight.
                        self.assertTrue(all(row["error"] == 0. for row in rows))
                    else:
                        self.assertTrue(all(row["error"] < 40. for row in rows))

    def test_alternate_routes_keep_control_when_matching_the_shot_line(self):
        from academy_episode import episode
        for skill in ("positioning", "avoid_demo"):
            row = episode(skill, 2, 3, .8, variant=1)
            self.assertTrue(row["success"])
            self.assertLess(row["error"], 2.)
            self.assertGreater(row["stability"], .5)

    def test_blind_flip_and_single_turn_cannot_finish_tactical_drills(self):
        from drill_audit import probe
        for size in (1, 2, 3):
            sim = Simulation(0, size)
            for level in (0., .8):
                for seed in range(4):
                    with self.subTest(size=size, level=level, seed=seed):
                        self.assertFalse(probe("avoid_demo", size, seed, level, lambda t:
                            Controls(t % 2, jump=t in (3, 4, 8), pitch=-1 if t == 8 else 0), arena=sim))
                        self.assertFalse(probe("positioning", size, seed, level, lambda t:
                            Controls(1., boost=True, steer=int(t == 0)), arena=sim))

    def test_teacher_reads_the_rush_and_establishes_cover_at_different_speeds(self):
        sim = Simulation(0)
        leaps = []
        for skill in ("avoid_demo", "positioning"):
            for level in (0., .8):
                for seed in (0, 1):
                    sim.fresh_cars()
                    moves = []
                    def follow(frame, tick):
                        if tick == 0:
                            moves.extend(demonstration(skill, frame, Random(seed)))
                        command = moves[tick](frame)
                        if command.jump and frame.me.grounded:
                            leaps.append(tick)
                        return command
                    with self.subTest(skill=skill, level=level, seed=seed):
                        self.assertTrue(self.play(sim, 0, skill, level, follow, seed))
        self.assertGreater(len(set(leaps)), 1)

    def test_avoidance_allows_a_swerve_but_requires_controlled_recovery(self):
        sim = Simulation(0)
        def swerve(frame, tick):
            car = frame.me
            dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
            turn = _aim(car, dx, dy) - .15 * car.angular[2]
            steer = 0 if tick < 5 else -1 if tick < 9 else 1 if turn > .05 else -1 if turn < -.05 else 0
            return Controls(1., steer)
        self.assertTrue(self.play(sim, 0, "avoid_demo", .8, swerve, 0))
        self.assertFalse(self.play(sim, 0, "avoid_demo", 0., lambda _, t: Controls(.35, jump=7 <= t <= 10)))

    def test_demolition_by_ally_excluded_and_callback_released(self):
        sim = Simulation(7, 2)
        drill = reset(sim, 2, 0, "demo", Random(3), 0.)
        learner, ally = sim._cars[0], sim._cars[2]
        start = learner.get_state()
        learner.set_state(ally.get_state())
        ally.set_state(start)
        sim._observe()
        for tick in range(30):
            controls = [Controls(), Controls(), driver("demo", drill, sim.frame(2), tick), Controls()]
            before = sim.frame(0)
            drill.override(sim, controls, tick)
            sim.step_neural(*controls)
            _, success = drill.step(sim, before, sim.frame(0), controls[0], False)
            self.assertFalse(success)
            if drill.failed:
                break
        self.assertEqual(drill.demos, [(ally.id, sim.frame(1).me.id)])
        self.assertEqual(sys.getrefcount(drill.demos), 2)

    def test_bad_inputs(self):
        sim = Simulation(9)
        for slot, skill, level in ((2, "demo", 0), (0, "fake", 1.1), (1, "unknown", .5)):
            with self.assertRaises(ValueError):
                reset(sim, 1, slot, skill, Random(5), level)


if __name__ == "__main__":
    unittest.main()
