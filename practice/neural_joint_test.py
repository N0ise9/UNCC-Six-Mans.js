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
from neural_play import Arena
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
        same_touches = Counter()
        joint.adapt(same_touches, Counter(joint_2_tracked=40, joint_2_released=40, joint_2_completed=25))
        self.assertGreater(skill["joint_2"], 2 * joint.levels(same_touches)["joint_2"])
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

    def play(self, *, mode="retain", seed=0):
        # The sender turns onto the passing line. The receiver delays the run
        # until the ball is on the way and controls it after the first touch.
        sim = Simulation(137, 2)
        practice = joint.Pass(reset(sim, 2, 0, "pass_play", Random(seed), 0., joint=True))
        before = [sim.frame(i) for i in (0, 2)]
        credits = []
        for tick in range(120):
            commands = [pass_controls(practice.drill, i == 0, tick, 19, frame)
                        for i, frame in enumerate(before)]
            if mode in ("stationary", "idle"):
                commands[1] = Controls()
            if mode == "pulse":
                commands[1] = Controls(float(practice.released and practice.actions[1] < 4))
            if mode == "coast" and practice.receiver is not None:
                commands[1] = Controls()
            if mode in ("idle", "straight"):
                commands[0] = Controls(float(mode == "straight"))
            end = sim.step_neural(commands[0], Controls(), commands[1], Controls())
            frames = [sim.frame(i) for i in (0, 2)]
            rival = mode == "cut" and practice.released or mode == "lose" and practice.receiver is not None
            snap = [replace(sim.frame(i), touched=True) if i == 1 and rival else sim.frame(i)
                    for i in range(4)]
            if practice.released and practice.receiver is None and frames[1].touched:
                if mode == "simultaneous":
                    frames[0] = snap[0] = replace(frames[0], touched=True)
                elif mode == "goal_at_reception":
                    frames = [replace(f, scores=(1, 0)) for f in frames]
                    snap[::2] = frames
                    end = True
                elif mode == "unobserved":
                    practice = joint.Pass(practice.drill)
            timeout = mode == "timeout" and practice.receiver is not None
            with patch.object(sim, "frame", side_effect=snap.__getitem__):
                rewards, done = practice.step(sim, before, frames, commands, end or timeout or tick == 119)
            credits.append(rewards)
            if mode == "capture" and practice.receiver is not None:
                return practice, sim, before, frames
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
        reception = credits.index([.10, .10])
        self.assertEqual(credits[reception + 12], [.36, .45])
        self.assertEqual(len(credits) - reception - 1, 45)
        self.assertEqual(sum(row[1] == .14 for row in credits), 1)
        self.assertEqual(sum(row[1] == .25 for row in credits), 1)
        for field in ("tracked", "released", "received", "completed", "followed", "retained",
                      "continued", "cushioned", "carried"):
            self.assertEqual(metrics[field], 1)
        self.assertEqual(metrics["intercepted"], 0)
        timeout, _ = self.play(mode="timeout")
        self.assertEqual((timeout["completed"], timeout["followed"], timeout["retained"]), (1, 0, 0))

    def test_speed_match_needs_active_driving_after_the_reception(self):
        metrics, credits = self.play(mode="coast")
        reception = credits.index([.10, .10])
        self.assertEqual(metrics["completed"], 1)
        self.assertEqual((metrics["cushioned"], metrics["carried"]), (0, 0))
        self.assertTrue(all(row == [0., 0.] for row in credits[reception + 1:]))

    def test_a_short_launch_does_not_reserve_pass_credit_forever(self):
        result, credits = self.play(mode="pulse")
        self.assertTrue(result["released"])
        self.assertEqual(result["completed"], 0)
        self.assertNotIn([.10, .10], credits)

    def test_coasting_cannot_advance_retention_even_if_the_ball_stays_nearby(self):
        practice, sim, before, frames = self.play(mode="capture")
        with patch.object(joint, "owns_ball", return_value=True):
            for _ in range(12):
                after = [replace(f, touched=False) for f in frames]
                rewards, done = practice.step(sim, frames, after, [Controls(), Controls()], False)
                self.assertEqual(rewards, [0., 0.])
        self.assertTrue(practice.followed)
        self.assertFalse(practice.retained)

    def test_one_pulse_during_proximity_cannot_earn_retention_bonus(self):
        practice, sim, before, frames = self.play(mode="capture")
        # Prior activity and displacement alone cannot unlock the last
        # three control samples; the receiver must still be driving.
        practice.actions[1] = 4
        practice.inactive[1] = 0
        with patch.object(joint, "owns_ball", side_effect=lambda frame: practice.ticks >= 10):
            for index in range(12):
                after = [replace(f, touched=False) for f in frames]
                after[1] = replace(after[1], me=replace(after[1].me, pos=(100, 300, 17), vel=(220, 0, 0)))
                controls = [Controls(), Controls(throttle=float(index == 9))]
                rewards, _ = practice.step(sim, after, after, controls, False)
                self.assertEqual(rewards, [0., 0.])
        self.assertTrue(practice.followed)
        self.assertFalse(practice.retained)

    def test_empty_boost_cannot_turn_a_coast_into_active_possession(self):
        practice, sim, _, frames = self.play(mode="capture")
        frames = [replace(f, touched=False) for f in frames]
        frames[1] = replace(frames[1], me=replace(frames[1].me, pos=(100, 300, 17), vel=(220, 0, 0), boost=0))
        with patch.object(joint, "owns_ball", return_value=True):
            for _ in range(12):
                rewards, _ = practice.step(sim, frames, frames, [Controls(), Controls(boost=True)], False)
                self.assertEqual(rewards, [0., 0.])
        self.assertTrue(practice.followed)
        self.assertFalse(practice.retained)
        self.assertEqual((practice.actions[1], practice.active_control), (0, 0))

    def test_reception_on_arena_deadline_still_gets_three_seconds(self):
        arena = Arena(2, Random(137), "situations")
        with patch.object(arena.rng, "random", return_value=.75):
            arena.reset(dict(live={}, prior={}, replays={}, timing={}), [], [], {})
        arena.slot = arena.team = 0
        arena.sim = Simulation(137, 2)
        arena.rivals = lambda frames, first: [Controls(), Controls()]
        arena.length = 43  # Exactly the decision on which this pass arrives.
        arena.new_play(reset(arena.sim, 2, 0, "pass_play", Random(0), 0., joint=True))
        for tick in range(120):
            commands = [pass_controls(arena.joint, i == 0, tick, 19, seat.frame)
                        for i, seat in enumerate(arena.learners)]
            _, done, _ = arena.act_team(commands)
            if done:
                break
        self.assertEqual((arena.ticks, arena.passing.ticks), (88, 45))
        self.assertEqual(arena.stats["joint_2_retained"], 1)

    def test_receiver_can_finish_even_without_long_possession(self):
        metrics, credits = self.play(seed=40)
        self.assertEqual((metrics["shot"], metrics["converted"], metrics["retained"]), (1, 1, 0))
        self.assertEqual(credits[-1], [.12, .48])
        self.assertGreater(len(credits), 75)
        denied, credits = self.play(mode="lose", seed=40)
        self.assertEqual((denied["shot"], denied["converted"]), (1, 0))
        self.assertEqual(credits[-1], [0., 0.])

    def test_unobserved_launch_and_ambiguous_reception_never_start_follow_up(self):
        for mode in ("simultaneous", "unobserved", "goal_at_reception"):
            row, credits = self.play(mode=mode, seed=40)
            self.assertEqual(row["completed"], int(mode == "goal_at_reception"))
            for name in ("continued", "shot", "converted", "followed", "retained"):
                self.assertEqual(row[name], 0)
            self.assertLessEqual(credits[-1][1], .10 if mode == "goal_at_reception" else 0.)

    def test_do_not_inherit_an_existing_shot_or_credit_a_deflection(self):
        practice, sim, before, frames = self.play(mode="capture")
        self.assertFalse(practice.shot)
        incoming = [replace(f, ball=(0, 3000, 93), velocity=(0, 1600, 0)) for f in before]
        deflected = [replace(f, ball=(0, 3100, 93), velocity=(280, 1500, 0)) for f in frames]
        rewards = [0., 0.]
        practice._contact(1, incoming, deflected, rewards)
        self.assertEqual(rewards, [0., 0.])
        self.assertFalse(practice.shot)
        for i in (0, 1):
            practice, sim, before, frames = self.play(mode="capture", seed=40)
            self.assertTrue(practice.shot)
            goal = [replace(f, touched=j == i, scores=(1, 0)) for j, f in enumerate(frames)]
            rewards, done = practice.step(sim, frames, goal, [Controls(), Controls()], True)
            self.assertTrue(done)
            self.assertFalse(practice.converted)
            self.assertEqual(rewards, [0., 0.])

    def test_relay_requires_second_player_to_run_onto_a_clean_delivery(self):
        for mode in ("active", "parked", "scramble", "heavy"):
            practice, sim, before, frames = self.play(mode="capture")
            # Same starting ball and outgoing motion. Only one run should
            # convert the delivery into a controlled onward pass.
            old = [replace(f, ball=(0, 0, 93), velocity=(600, 0, 0)) for f in before]
            sent = [replace(f, ball=(0, 0, 93), velocity=(1000, 1000, 0)) for f in frames]
            sent[0] = replace(sent[0], me=replace(sent[0].me, pos=(480, 0, 17), vel=(0, 300, 0)))
            practice._contact(1, old, sent, [0., 0.])
            commanded = [Controls(float(mode != "parked")), Controls()]
            prior = sent
            for tick in range(1, 10):
                ball = (tick * 66, tick * 66, 93)
                cmd_car = replace(sent[0].me, pos=(510, tick * 51, 17), vel=(800, 970, 0))
                after = [replace(f, me=cmd_car if not j else f.me, ball=ball,
                                 touched=tick == 9 and (j == 0 or mode == "scramble"),
                                 velocity=(2000, 0, 0) if mode == "heavy" and tick == 9 else f.velocity)
                         for j, f in enumerate(sent)]
                rewards, done = practice.step(sim, prior, after, commanded, False)
                prior = after
            self.assertEqual(practice.onward, mode == "active")
            self.assertEqual(rewards, [.2, .3] if mode == "active" else [0., 0.])

    def test_receiver_guidance_waits_for_real_nearby_arrival_and_masks_other_controls(self):
        sim = Simulation(137, 2)
        practice = joint.Pass(reset(sim, 2, 0, "pass_play", Random(0), 0., joint=True))
        frames = [sim.frame(i) for i in (0, 2)]
        self.assertEqual(list(practice.guidance(frames)), [])
        practice.released = True
        practice.outlets[1] = frames[1].me, True
        self.assertEqual(list(practice.guidance(frames)), [])
        me = replace(frames[1].me, pos=(0, 0, 17), vel=(0, 0, 0), yaw=0.)
        frames[1] = replace(frames[1], me=me, ball=(-200, 0, 93), velocity=(950, 0, 0))
        self.assertEqual(list(practice.guidance(frames)), [(1, {"throttle": 1., "boost": False})])
        frames[1] = replace(frames[1], me=replace(me, vel=(500, 0, 0)), ball=(300, 0, 93),
                            velocity=(-950, 0, 0))
        self.assertEqual(list(practice.guidance(frames)), [(1, {"throttle": -1., "boost": False})])

    def test_interception_is_distinct_from_loss_after_reception(self):
        cut, _ = self.play(mode="cut")
        self.assertEqual((cut["released"], cut["intercepted"], cut["completed"]), (1, 1, 0))
        lost, credits = self.play(mode="lose")
        self.assertEqual((lost["released"], lost["intercepted"], lost["completed"]), (1, 0, 1))
        self.assertEqual((lost["followed"], lost["retained"]), (1, 0))
        self.assertLess(credits[-1][1], 0.)
