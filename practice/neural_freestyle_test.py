"""Check trick outcomes separately from match qualification."""
from random import Random
from unittest import TestCase

from arena import Controls
from neural_drills import Attempt
from neural_freestyle import DEMOS, SKILLS, STAGED, demonstration, prerequisite, reset
from simulation import Simulation


class FreestyleTests(TestCase):
    def setUp(self):
        self.sim = Simulation(61)

    def run_trick(self, name, slot, seed, action=None):
        drill = Attempt(reset(self.sim, 1, slot, name, Random(seed), 0.))
        frame = self.sim.neural_frame(slot)
        path = demonstration(name, frame, Random(seed)) if action is None else []
        total = 0.
        for i in range(90):
            commands = [Controls(), Controls()]
            commands[slot] = action if action else path[i] if i < len(path) else Controls()
            done = self.sim.step_neural(*commands) or i == 89
            after = self.sim.neural_frame(slot)
            reward, ok = drill.step(self.sim, frame, after, commands[slot], done)
            total += reward
            self.assertLessEqual(total, .60001)
            if ok:
                self.assertAlmostEqual(total, .6)
                return True
            if done:
                break
            frame = after
        return False

    def test_verified_timed_tricks_on_both_teams(self):
        for name in DEMOS:
            for slot in (0, 1):
                with self.subTest(name=name, slot=slot):
                    # Curved wall contacts vary with the starting point.
                    # Try a range of starts, requiring a full native success.
                    seeds = range(64) if name == "turtle" else (2, 4, 8)
                    self.assertTrue(any(self.run_trick(name, slot, seed) for seed in seeds))

    def test_partial_progress_is_bounded_and_never_completes_the_trick(self):
        forward = Controls(throttle=1)
        tilt = Controls(throttle=1, pitch=1)
        jump = Controls(throttle=1, pitch=1, jump=True)
        starts = {
            "horse_dash": [jump, tilt] + [forward] * 15,
            "hel_jump": [jump] + [tilt] * 3 + [forward] * 16,
            "lix_jump": [forward] * 10,
            "shuffle": [Controls(throttle=1, roll=1)] * 12,
            "ceiling_musty_double": [tilt] * 8 + [forward] * 22,
            "sonic_flip": [forward] * 7 + [jump, forward, Controls(throttle=1, jump=True, pitch=-1)] + [forward] * 20,
        }
        for name, path in starts.items():
            with self.subTest(name=name):
                drill = Attempt(reset(self.sim, 1, 0, name, Random(2), 0.))
                before = self.sim.neural_frame(0)
                paid = 0.
                for action in path:
                    done = self.sim.step_neural(action, Controls())
                    after = self.sim.neural_frame(0)
                    reward, success = drill.step(self.sim, before, after, action, done)
                    self.assertFalse(success)
                    self.assertGreaterEqual(reward, 0)
                    paid += reward
                    if done or drill.task.closed:
                        break
                    before = after
                self.assertGreater(paid, 0)
                self.assertLessEqual(paid, .45001)

    def test_easy_starts_still_require_deliberate_control(self):
        for slot in (0, 1):
            for name in ("sonic_flip", "two_wheel_drift", "turtle"):
                for seed in (2, 4, 8):
                    self.assertFalse(self.run_trick(name, slot, seed, Controls(throttle=1)), (name, slot, seed))

    def test_real_prerequisites_do_not_grant_the_full_skill(self):
        for name in STAGED:
            for slot in (0, 1):
                rng = Random(7)
                drill = Attempt(reset(self.sim, 1, slot, name, rng, 0.), name, 1)
                before = self.sim.neural_frame(slot)
                for action in prerequisite(name, before, rng):
                    path = [Controls(), Controls()]
                    path[slot] = action
                    done = self.sim.step_neural(*path)
                    after = self.sim.neural_frame(slot)
                    _, complete = drill.step(self.sim, before, after, action, done)
                    self.assertFalse(complete, (slot, name))
                    before = after
                    if drill.reached == 2 or done or drill.finished:
                        break
                self.assertEqual(drill.reached, 2, (slot, name))

    def test_straight_driving_cannot_complete_tricks(self):
        for name in SKILLS:
            self.assertFalse(self.run_trick(name, 0, 4, Controls(throttle=1.)), name)

    def test_regular_dodge_and_neutral_jump_are_not_stalls(self):
        for move in (Controls(jump=True), Controls(jump=True, yaw=1., roll=1.)):
            self.assertFalse(self.run_trick("stall", 1, 4, move))
