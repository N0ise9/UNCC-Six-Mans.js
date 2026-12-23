from math import dist, pi
from random import Random
from types import SimpleNamespace
import unittest

from arena import Car, Controls, Frame
from neural_air import SKILLS, _Flight, carry_follow, demonstration, reset
from simulation import Simulation


class AirTests(unittest.TestCase):
    def start(self, skill):
        self.drill = _Flight(0, skill)
        self.other = SimpleNamespace(touched=False)
        self.state = SimpleNamespace(got_flip_reset=lambda: True, has_flipped=True,
                                     wheels_with_contact=(False,) * 4)
        self.sim = SimpleNamespace(_cars=[SimpleNamespace(get_state=lambda: self.state), None],
                                   frame=lambda i: self.other)
        self.last = Frame(0., Car(1, 0, (0, 0, 600), (0, 900, 0), 0, 70, False),
                          (), (0, 230, 680), (0, 900, 0), flip_available=False)
        self.total = 0.
        self.tick()

    def tick(self, hit=False, *, y=None, z=790, speed=1000, vz=0, gap=None, flip=False,
             grounded=False, jump=False, roll=0., turn=0.):
        if y is None:
            y = self.last.ball[1] + speed / 15
        if gap is None:
            gap = 120 if hit else 240
        car = Car(1, 0, (0, y-gap, z-85), (0, 900, 0), 0, 70, grounded, roll=roll)
        frame = Frame(self.last.time + 1/15, car, (), (0, y, z), (0, speed, vz),
                      touched=hit, flip_available=flip)
        reward, success = self.drill.step(self.sim, self.last, frame, Controls(jump=jump, roll=turn), False)
        self.last = frame
        self.total += reward
        self.assertGreaterEqual(reward, 0.)
        self.assertLessEqual(self.total, 1.2 + 1e-7)
        return success

    def test_carry_separate_contacts_and_no_contest(self):
        for interruption in ("continuous", "rival", "landing", "loose", "none"):
            self.start("air_dribble")
            for _ in range(2):
                self.assertFalse(self.tick(True))
                self.other.touched = interruption == "rival"
                for _ in range(4):
                    self.assertFalse(self.tick(gap={"continuous": 120, "loose": 600}.get(interruption),
                                               grounded=interruption == "landing"))
                self.other.touched = False
            self.assertEqual(self.tick(True), interruption == "none")
            self.assertFalse(self.tick(True))

    def test_board_requires_a_clean_reversal_then_a_shot(self):
        for skill, required in zip(("backboard", "double_touch", "triple_touch", "quad_touch"),
                                   range(4)):
            for case in ("good", "no_wall", "contested", "short", "extra", "high"):
                self.start(skill)
                for i in range(required - int(case == "short") + int(case == "extra")):
                    self.assertFalse(self.tick(True, y=2600 + 600*i))
                    self.tick()
                self.assertEqual(self.drill.extra_setup, case == "extra")
                self.tick(y=4990, speed=1500)
                self.other.touched = case == "contested"
                self.tick(y=5000 if case != "no_wall" else 4700, speed=-850)
                self.other.touched = False
                self.tick(y=4890, speed=-850)
                ok = self.tick(True, y=4800, speed=1100, vz=500 if case == "high" else -950)
                self.assertEqual(ok, case == "good" or (case == "short" and required == 0))
                self.assertFalse(self.tick(True))

    def test_timed_turn_and_chase_finish_varied_chains_on_both_teams(self):
        sim = Simulation(42)
        for skill, setups in (("double_touch", 1), ("triple_touch", 2), ("quad_touch", 3)):
            finished = set()
            for seed in range(12):
                for slot in (0, 1):
                    for variant in range(3):
                        sim.fresh_cars()
                        rng = Random(seed)
                        drill = reset(sim, 1, slot, skill, rng, .35)
                        before = sim.neural_frame(slot)
                        for proposal in demonstration(skill, before, rng, variant=variant):
                            command = proposal(before) if callable(proposal) else proposal
                            controls = [Controls(), Controls()]
                            controls[slot] = command
                            done = sim.step_neural(*controls)
                            after = sim.neural_frame(slot)
                            _, success = drill.step(sim, before, after, command, done)
                            if success:
                                self.assertEqual(drill.count, setups)
                                self.assertTrue(drill.rebound and after.touched and drill.approach.aligned)
                                finished.add(slot)
                            if done or drill.closed:
                                break
                            before = after
                        if success:
                            break
                if len(finished) == 2:
                    break
            self.assertEqual(finished, {0, 1}, skill)

    def test_reset_requires_native_confirmation_and_new_flip(self):
        for case in ("native", "missing", "already", "no_contact", "no_turn"):
            self.start("flip_reset")
            self.state.got_flip_reset = lambda: case != "missing"
            if case == "already":
                self.tick(flip=True)
            self.tick(flip=case == "already", gap=170, roll=pi, turn=int(case != "no_turn"))
            self.assertEqual(self.tick(case != "no_contact", flip=True), case == "native")
            if case == "native":
                self.tick(flip=True)
                self.assertFalse(self.tick(True, y=4550, speed=1100, vz=-500, jump=True))
                self.assertAlmostEqual(self.total, 1.2)

    def test_real_starts(self):
        for size in (1, 2, 3):
            sim = Simulation(42, size)
            for skill in SKILLS:
                for slot in range(2 * size):
                    for level in (0., 1.):
                        drill = reset(sim, size, slot, skill, Random(slot), level)
                        before = sim.neural_frame(slot)
                        self.assertFalse(before.flip_available)
                        self.assertGreater(dist(before.me.pos, before.ball), 200)
                        done = sim.step_neural(*([Controls()] * (2 * size)))
                        after = sim.neural_frame(slot)
                        self.assertFalse(after.touched)
                        self.assertEqual(drill.step(sim, before, after, Controls(), done), (0., False))

    def test_real_wheel_reset_and_backboard_read(self):
        sim = Simulation(42)
        for skill, seed, roll in (("flip_reset", 1, 1), ("flip_reset", 2, -1),
                                  ("flip_reset", 2, 0), ("backboard", 11, 0)):
            slot = seed % 2
            rng = Random(seed)
            drill = reset(sim, 1, slot, skill, rng, 0.)
            before = sim.neural_frame(slot)
            path = demonstration(skill, before, rng)
            successes = 0
            for step in range(24):
                command = path[step] if skill == "backboard" else Controls(roll=roll if step < 3 else 0.)
                done = sim.step_neural(command, command)
                after = sim.neural_frame(slot)
                _, ok = drill.step(sim, before, after, command, done)
                successes += int(ok)
                if done:
                    break
                before = after
            self.assertEqual(successes, int(bool(roll) or skill == "backboard"))

    def test_backboard_pursuit_can_meet_a_varied_return_after_the_bounce(self):
        sim = Simulation(42)
        finishes = 0
        for seed in range(16):
            sim.fresh_cars()
            rng = Random(seed)
            drill = reset(sim, 1, 0, "backboard", rng, .4)
            before = sim.neural_frame(0)
            for follow in demonstration("backboard", before, rng, variant=1):
                command = follow(before)
                done = sim.step_neural(command, Controls())
                after = sim.neural_frame(0)
                _, won = drill.step(sim, before, after, command, done)
                if won:
                    self.assertTrue(drill.rebound and after.touched)
                    finishes += 1
                if done or drill.closed:
                    break
                before = after
        self.assertGreaterEqual(finishes, 3)

    def test_incoming_ball_is_not_a_read_and_a_roll_tap_is_not_a_reset(self):
        sim = Simulation(42)
        for name in SKILLS:
            for control in (Controls(), Controls(boost=True), Controls(roll=1)):
                for seed in (0, 1, 2, 11):
                    sim.fresh_cars()
                    task = reset(sim, 1, 0, name, Random(seed), 0.)
                    before = sim.neural_frame(0)
                    for i in range(45):
                        action = control if not i or not control.roll else Controls()
                        done = sim.step_neural(action, Controls())
                        after = sim.neural_frame(0)
                        _, success = task.step(sim, before, after, action, done)
                        self.assertFalse(success, (name, seed, control))
                        if done or task.closed:
                            break
                        before = after

    def test_contact_cannot_stabilize_a_blind_spin_for_reset_credit(self):
        sim = Simulation(42)
        for seed, roll in ((1, 1), (2, -1), (3, -1)):
            for brake in (True, False):
                sim.fresh_cars()
                task = reset(sim, 1, 0, "flip_reset", Random(seed), 0.)
                before = sim.neural_frame(0)
                native = success = False
                for tick in range(15):
                    action = Controls(roll=roll if tick < 3 or not brake else 0)
                    done = sim.step_neural(action, Controls())
                    after = sim.neural_frame(0)
                    native |= sim._cars[0].get_state().got_flip_reset()
                    _, ok = task.step(sim, before, after, action, done)
                    success |= ok
                    before = after
                    if done or task.closed:
                        break
                if seed in (1, 2):
                    self.assertTrue(native, (seed, brake))
                self.assertEqual(success, brake, seed)

    def test_verified_adaptive_air_carry_creates_more_lessons_than_fixed_timing(self):
        sim = Simulation(42)
        results = {kind: set() for kind in ("fixed", "adaptive", "blind")}
        # Same held-out starts for all three controls, alternate both sides.
        for seed in range(101, 161):
            for kind in results:
                rng = Random(seed)
                sim.fresh_cars()
                slot = seed % 2
                drill = reset(sim, 1, slot, "air_dribble", rng, (seed % 5) * .04)
                before = sim.neural_frame(slot)
                for action in demonstration("air_dribble", before, rng):
                    if kind == "adaptive" and drill.count:
                        action = carry_follow(before)
                    elif kind == "blind":
                        action = Controls(boost=True)
                    moves = [Controls(), Controls()]
                    moves[slot] = action
                    done = sim.step_neural(*moves)
                    after = sim.neural_frame(slot)
                    _, success = drill.step(sim, before, after, action, done)
                    if success:
                        self.assertEqual(drill.count, 3)
                        results[kind].add(seed)
                    if done or drill.closed:
                        break
                    before = after
        self.assertFalse(results["blind"], results)
        self.assertTrue(results["adaptive"] - results["fixed"], results)

    def test_real_chains_require_timed_boost_and_all_separate_contacts(self):
        sim = Simulation(42)
        for skill, count in (("air_dribble", 3), ("double_touch", 1), ("triple_touch", 2), ("quad_touch", 3)):
            for active in (False, True):
                with self.subTest(skill=skill, active=active):
                    rng = Random(0)
                    drill = reset(sim, 1, 0, skill, rng, 0.)
                    before = sim.neural_frame(0)
                    total = 0.
                    for proposal in demonstration(skill, before, rng):
                        control = proposal if active else Controls()
                        done = sim.step_neural(control, Controls())
                        after = sim.neural_frame(0)
                        reward, success = drill.step(sim, before, after, control, done)
                        total += reward
                        if drill.closed:
                            break
                        before = after
                    self.assertEqual(success, active)
                    if active:
                        self.assertEqual(drill.count, count)
                        self.assertEqual(drill.rebound, skill != "air_dribble")
                        self.assertAlmostEqual(total, 1.2)


if __name__ == "__main__":
    unittest.main()
