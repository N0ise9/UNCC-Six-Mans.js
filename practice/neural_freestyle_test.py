"""Check trick outcomes separately from match qualification."""
from random import Random
from types import SimpleNamespace
from unittest import TestCase
from dataclasses import replace

from arena import Controls
from neural_drills import Attempt
from neural_examples import Examples
from neural_freestyle import DEMOS, SKILLS, STAGED, demonstration, prerequisite, reset
from simulation import Simulation


class FreestyleTests(TestCase):
    def setUp(self):
        self.sim = Simulation(61)

    def run_trick(self, name, slot, seed, action=None, *, level=0.):
        if name in STAGED:
            self.sim.fresh_cars()
        drill = Attempt(reset(self.sim, 1, slot, name, Random(seed), level))
        frame = self.sim.neural_frame(slot)
        path = demonstration(name, frame, Random(seed)) if action is None else []
        total = 0.
        for i in range(90):
            commands = [Controls(), Controls()]
            command = action if action else path[i] if i < len(path) else Controls()
            commands[slot] = command(frame) if callable(command) else command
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
        self.assertLessEqual(set(STAGED), set(DEMOS))
        for name in DEMOS:
            for slot in (0, 1):
                with self.subTest(name=name, slot=slot):
                    # Curved wall contacts vary with the starting point.
                    # Try a range of starts, requiring a full native success.
                    seeds = range(64) if name == "turtle" else (2, 4, 8)
                    self.assertTrue(any(self.run_trick(name, slot, seed) for seed in seeds))

    def test_fast_hel_jump_entries_slow_before_the_partial_wheel_landing(self):
        for slot in (0, 1):
            for level in (.5, .7, .9, 1.):
                with self.subTest(slot=slot, level=level):
                    self.assertGreaterEqual(sum(self.run_trick("hel_jump", slot, seed, level=level)
                                                for seed in range(5)), 4)

    def test_hel_jump_settles_before_takeoff_and_keeps_the_reset_with_low_drift(self):
        from academy_audit import starts
        from academy_episode import episode
        for level, indices in ((2, (1, 4, 7)), (6, (4, 5, 8)), (7, (1, 3, 4, 7))):
            cases = [args for _, args in starts("hel_jump", level, 2026122650, 9)]
            for index in indices:
                with self.subTest(level=level, case=index):
                    row = episode(*cases[index])
                    jumps = [i for i, action in enumerate(row["actions"]) if action[5]]
                    self.assertGreaterEqual(jumps[0], 2)
                    self.assertEqual(jumps, [jumps[0], jumps[0]+16])
                    self.assertTrue(row["success"])
                    self.assertLessEqual(row["error"], 2.)

    def test_partial_progress_is_bounded_and_never_completes_the_trick(self):
        forward = Controls(throttle=1)
        tilt = Controls(throttle=1, pitch=1)
        jump = Controls(throttle=1, pitch=1, jump=True)
        starts = {
            "horse_dash": [jump, tilt] + [forward] * 15,
            "hel_jump": [jump] + [tilt] * 3 + [forward] * 16,
            "lix_jump": [forward] * 10,
            "shuffle": [Controls(throttle=1, roll=1, steer=-1)] * 12,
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

    def test_turtle_needs_an_adjustment_before_the_wall_touch(self):
        # This fixed input used to ride the curve and complete the drill.
        held = Controls(throttle=1, boost=True, pitch=-1)
        for seed in (1, 2, 5, 6, 15, 20):
            self.assertFalse(self.run_trick("turtle", 0, seed, held))
        self.assertTrue(self.run_trick("turtle", 0, 1))

    def test_blind_roll_reversal_cannot_spin_out_of_a_wheel_reset(self):
        from drill_audit import EXTENDED, probe
        for name, level in (("pancake", .5), ("flip_reset", 0.)):
            for seed in range(3):
                self.assertFalse(probe(name, 1, seed, level, EXTENDED["roll2"], arena=self.sim), (name, seed))

    def test_real_prerequisites_do_not_grant_the_full_skill(self):
        for name in STAGED:
            for slot in (0, 1):
                # This test stops at the first partial contact. Start the
                # next case on a clean field with no residual wheel impulse.
                self.sim.fresh_cars()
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

    def test_complete_paths_reach_the_real_specialist_buffer(self):
        examples = Examples(78)
        for name in STAGED:
            with self.subTest(name=name):
                # Include traffic, the actual control quantizer and reused
                # arenas. Failed proposals must never create a full example.
                for _ in range(12):
                    examples.specialist(name)
                self.assertIn(name, examples.specialists)
                self.assertTrue(all(0 < len(x) == len(y) <= 90 for x, y in examples.specialists[name]))
        self.assertFalse(examples.setups)

    def test_low_dodge_landing_cannot_reuse_an_old_dodge_torque(self):
        before = reset(self.sim, 1, 0, "horse_dash", Random(8), 0.).start
        before = replace(before, flip_available=True, me=replace(
            before.me, grounded=False, pos=(0., 0., 26.), vel=(0., 750., -70.)))
        for impulse, contact, torque, accepted in (
                (30, 0, 1., False), (450, .1, 1., False), (450, 0, -1., False), (450, 0, 1., True)):
            with self.subTest(impulse=impulse, contact=contact, torque=torque):
                task = reset(self.sim, 1, 0, "horse_dash", Random(8), 0.)
                after = replace(before, time=1 / 15, me=replace(
                    before.me, grounded=True, pos=(0., 50., 17.), vel=(0., 750. + impulse, 0.)))
                state = SimpleNamespace(wheels_with_contact=(True,) * 4, has_flipped=False,
                                        car_contact_cooldown_timer=contact, flip_rel_torque=SimpleNamespace(y=torque))
                simulated = SimpleNamespace(_cars=[SimpleNamespace(get_state=lambda: state)])
                _, success = task.step(simulated, before, after, Controls(jump=True, pitch=-1), False)
                self.assertFalse(success)
                self.assertEqual(task.chain, int(accepted))

    def test_straight_driving_cannot_complete_tricks(self):
        for name in SKILLS:
            self.assertFalse(self.run_trick(name, 0, 4, Controls(throttle=1.)), name)

    def test_passive_bounce_roll_tap_and_driving_on_the_edge_are_not_completions(self):
        for name in ("pogo", "pancake", "two_wheel_drift", "turtle", "ceiling_musty_double"):
            for seed in (0, 2, 7):
                self.sim.fresh_cars()
                task = reset(self.sim, 1, 0, name, Random(seed), 0.)
                before = self.sim.neural_frame(0)
                path = demonstration(name, before, Random(seed))
                for i in range(50):
                    action = Controls(roll=int(not i), throttle=int(not i))
                    if name == "two_wheel_drift":
                        action = path[0]  # never straighten out to drive away
                    elif name == "ceiling_musty_double":
                        action = path[i] if i < 13 else Controls()
                    elif name == "turtle":
                        action = Controls(boost=True)
                    done = self.sim.step_neural(action, Controls())
                    after = self.sim.neural_frame(0)
                    _, ok = task.step(self.sim, before, after, action, done)
                    self.assertFalse(ok, (name, seed))
                    if done or task.closed:
                        break
                    before = after

    def test_regular_dodge_and_neutral_jump_are_not_stalls(self):
        for move in (Controls(jump=True), Controls(jump=True, yaw=1., roll=1.)):
            self.assertFalse(self.run_trick("stall", 1, 4, move))
