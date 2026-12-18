"""Check coordinated starts, the pass funnel and the possession window."""
from collections import Counter
from dataclasses import replace
from math import dist
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Controls
import neural_joint as joint
from neural_examples import Examples
from neural_tactics import pass_controls, reset
from simulation import Simulation


class JointPassTests(TestCase):
    def test_pair_examples_require_control_and_teach_both_sides_in_each_mode(self):
        demos = Examples(seed=523)
        for size in (2, 3):
            with patch.object(demos, "_store", wraps=demos._store) as store:
                self.assertTrue(any(demos.passing(size) for _ in range(80)))
                self.assertEqual(store.call_count, 2)
                sender, receiver = (call.args[0] for call in store.call_args_list)
                self.assertTrue(any(row[2][0] == 2 for row in sender))
                self.assertEqual(sender[-1][2][0], 1)
                self.assertEqual(receiver[0][2][0], 1)
                self.assertEqual(receiver[-1][2][0], 2)
                self.assertGreater(len(receiver), len(sender))
        with patch("neural_examples.owns_ball", return_value=False):
            before = demos.count
            self.assertFalse(any(demos.passing(2) for _ in range(10)))
            self.assertEqual(demos.count, before)

    def test_learning_levels_ignore_single_player_attempts_and_preserve_history(self):
        c = Counter(joint_2=200, joint_2_won=14, level_pass_play_2=9000)
        old, _ = joint.report(c)
        self.assertEqual((old["attempts"], old["received"], old["tracked"]), (200, 14, 0))
        successes = Counter(joint_2_tracked=40, joint_2_released=40, joint_2_completed=25,
                            joint_2_retained=15)
        joint.adapt(c, successes)
        skill = joint.levels(c)
        self.assertGreater(skill["joint_2"], .5)
        self.assertEqual(skill["joint_3"], 0.)
        joint.adapt(c, Counter(joint_2_tracked=40, joint_3_tracked=40, joint_3_released=40))
        self.assertLess(joint.levels(c)["joint_2"], skill["joint_2"])
        self.assertLess(joint.levels(c)["joint_3"], .2)
        for level in (0., 1.):
            rng = Random(3)
            batch = [joint.difficulty(2, {"joint_2": level}, rng) for _ in range(150)]
            self.assertTrue(all(0 <= d <= 1 for d in batch))
            self.assertGreater(sum(abs(d - level) < .11 for d in batch), 90)
            self.assertLess(min(batch), .25)
            self.assertGreater(max(batch), .75)

    def test_pressure_boost_and_role_mix_works_on_both_teams(self):
        for size in (2, 3):
            sim, rng = Simulation(137, size), Random(7)
            pressured = Counter()
            low = set()
            outlets = set()
            for level in (0., 1.):
                for trial in range(80):
                    slot = trial % (2 * size)
                    drill = reset(sim, size, slot, "pass_play", rng, level, joint=True)
                    cars = [sim.frame(i).me for i in range(2 * size)]
                    d = cars[slot].direction
                    targets = [i for i, car in enumerate(cars) if car.team == slot % 2
                               and d * (car.pos[1] - sim.frame(slot).ball[1]) > 0]
                    self.assertEqual(len(targets), 1)
                    receiver = targets[0]
                    outlets.add((receiver - slot) % (2 * size))
                    self.assertEqual(drill.low_boost, min(cars[i].boost for i in (slot, receiver)) < 20)
                    if drill.low_boost:
                        low.add(cars[slot].boost < 20)
                    pressured[level] += int(drill.pressured)
                    for i, car in enumerate(cars):
                        self.assertLess(abs(car.pos[0]), 3900)
                        self.assertLess(abs(car.pos[1]), 4900)
                        self.assertTrue(all(dist(car.pos, other.pos) > 220 for other in cars[:i]))
            self.assertEqual(outlets, set(range(2, 2 * size, 2)))
            self.assertEqual(low, {True, False})
            self.assertGreater(pressured[1], pressured[0] + 20)

    def play(self, *, mode="retain"):
        # The sender turns onto the passing line. The receiver delays the run
        # until the ball is on the way and controls it after the first touch.
        sim = Simulation(137, 2)
        practice = joint.Pass(reset(sim, 2, 0, "pass_play", Random(0), 0., joint=True))
        before = [sim.frame(i) for i in (0, 2)]
        credits = []
        for tick in range(75):
            commands = [pass_controls(practice.drill, i == 0, tick, 19, frame)
                        for i, frame in enumerate(before)]
            if mode in ("stationary", "idle"):
                commands[1] = Controls()
            if mode in ("idle", "straight"):
                commands[0] = Controls(float(mode == "straight"))
            end = sim.step_neural(commands[0], Controls(), commands[1], Controls())
            frames = [sim.frame(i) for i in (0, 2)]
            rival = mode == "cut" and practice.released or mode == "lose" and practice.receiver is not None
            snap = [replace(sim.frame(i), touched=True) if i == 1 and rival else sim.frame(i)
                    for i in range(4)]
            timeout = mode == "timeout" and practice.receiver is not None
            with patch.object(sim, "frame", side_effect=snap.__getitem__):
                rewards, done = practice.step(sim, before, frames, commands, end or timeout or tick == 74)
            credits.append(rewards)
            if done:
                stats = Counter()
                practice.record(stats)
                return joint.report(stats)[0], credits
            before = frames
        self.fail("Pass did not end")

    def test_coasting_and_parked_receivers_earn_no_credit(self):
        for mode in ("idle", "straight", "stationary"):
            metrics, credits = self.play(mode=mode)
            self.assertEqual(metrics["released"], int(mode == "stationary"))
            self.assertEqual(metrics["completed"], 0)
            self.assertTrue(all(reward[1] == 0 for reward in credits))
            self.assertLessEqual(sum(row[0] for row in credits), 0)

    def test_open_lane_reward_is_once_and_retention_requires_follow_up(self):
        metrics, credits = self.play()
        self.assertEqual(sum(row[1] == .07 for row in credits), 1)
        self.assertEqual(sum(row[1] == .85 for row in credits), 1)
        self.assertEqual(credits[-1], [.08, .18])
        for field in ("tracked", "released", "received", "completed", "followed", "retained"):
            self.assertEqual(metrics[field], 1)
        self.assertEqual(metrics["intercepted"], 0)
        timeout, _ = self.play(mode="timeout")
        self.assertEqual((timeout["completed"], timeout["followed"], timeout["retained"]), (1, 0, 0))

    def test_interception_is_distinct_from_loss_after_reception(self):
        cut, _ = self.play(mode="cut")
        self.assertEqual((cut["released"], cut["intercepted"], cut["completed"]), (1, 1, 0))
        lost, credits = self.play(mode="lose")
        self.assertEqual((lost["released"], lost["intercepted"], lost["completed"]), (1, 0, 1))
        self.assertEqual((lost["followed"], lost["retained"]), (1, 0))
        self.assertLess(credits[-1][1], 0.)
