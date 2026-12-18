"""First touches and controlled follow-through in both attacking directions."""
from dataclasses import replace
from random import Random
from unittest import TestCase

from arena import Controls
from neural_drills import Attempt
from neural_examples import Examples
from neural_features import CHANNELS, commands, labels
import neural_ground as ground
from simulation import Simulation


def drive(i, drill):
    name = drill.skill
    turn = -drill.side * drill.start.me.direction
    if name in ground.FLICKS:
        return Controls(throttle=int(i % 5 == 0), jump=i in (7, 11), pitch=-1 if 7 <= i <= 11 else 0)
    if name == "ground_dribble":
        return Controls(throttle=int(i % 2 == 0))
    if name == "pacing":
        return Controls(throttle=-1 if i < 3 else 1)
    if name == "pathing":
        return Controls(throttle=1., steer=turn if i == 0 else 0.)
    if name in ("powerslide", "car_control"):
        release, counter, handbrake = (7, 3, 12) if name == "powerslide" else (6, 0, 2)
        steer = turn if i < release else -turn if i < release + counter else 0
        return Controls(throttle=1., steer=steer, handbrake=i < handbrake, boost=i >= release)
    return Controls(throttle=1., boost=name in ("speed", "placement", "direction"))


class GroundTests(TestCase):
    def setUp(self):
        self.sim = Simulation(412)

    def attempt(self, name, seed, slot=0, controls=drive):
        sim = self.sim
        drill = ground.reset(sim, 1, slot, name, Random(seed), 0.)
        before = sim.neural_frame(slot)
        total = 0.
        success = False
        for i in range(90):
            actions = [Controls(), Controls()]
            actions[slot] = controls(i, drill)
            done = sim.step_neural(*actions) or i == 89
            frame = sim.neural_frame(slot)
            bonus, ok = drill.step(sim, before, frame, actions[slot], done)
            self.assertGreaterEqual(bonus, 0.)
            total += bonus
            self.assertLessEqual(total, 1.20001)
            if ok:
                self.assertFalse(success)
                self.assertTrue(drill.contact)
                success = True
            if done or drill.closed:
                break
            before = frame
        return success

    def test_drives_on_both_sides(self):
        for slot in (0, 1):
            for name in ground.SKILLS:
                if name in ground.FLICKS[1:]:
                    continue
                with self.subTest(slot=slot, name=name):
                    self.assertTrue(any(self.attempt(name, n, slot) for n in (2, 0, 1, 4, 9)))

    def test_plain_flick_is_not_a_delayed_or_angled_one(self):
        for variant in ground.FLICKS[1:]:
            for n in (0, 2, 3):
                self.assertFalse(self.attempt(variant, n))

    def test_specialist_flicks_need_a_real_launch_after_the_turn_or_delay(self):
        for name in ground.FLICKS[1:]:
            self.assertIn(name, ground.DEMOS)
            for slot in (0, 1):
                with self.subTest(name=name, slot=slot):
                    rng = Random(6)
                    sim = Simulation(412)
                    task = ground.reset(sim, 1, slot, name, rng, .1)
                    trial = Attempt(task)
                    before = sim.neural_frame(slot)
                    progress = False
                    for guide in ground.demonstration(name, before, rng):
                        action = commands(labels({k: getattr(guide, k) for k in CHANNELS}))
                        pair = [Controls(), Controls()]
                        pair[slot] = action
                        goal = sim.step_neural(*pair)
                        after = sim.neural_frame(slot)
                        self.assertAlmostEqual(after.time - before.time, 1 / 15)
                        _, won = trial.step(sim, before, after, action, goal)
                        if task.angle is None and task.paid > .48:
                            self.assertFalse(won)
                            progress = True
                        if won:
                            break
                        before = after
                    self.assertTrue(progress)
                    self.assertTrue(won)
                    self.assertTrue(after.touched)
                    self.assertGreater(after.velocity[2], 240)
                    self.assertGreater(after.velocity[1] * after.me.direction, 1150)
                    self.assertGreater(ground.dist(after.velocity, before.velocity), 400)
                    if name == "flick_90":
                        self.assertTrue(1.31 <= task.angle <= 1.83)
                    elif name == "flick_45":
                        self.assertTrue(.51 <= task.angle < 1.05)
                    else:
                        self.assertGreaterEqual(task.delay, .4)

    def test_verified_flicks_reach_the_demonstration_pool(self):
        for name in ground.FLICKS[1:]:
            examples = Examples(25)
            self.assertTrue(any(examples.specialist(name) for _ in range(15)), name)
            self.assertGreater(examples.count, 0)

    def test_holding_boost_cannot_win_conservation_and_idle_does_not_score(self):
        for seed in (1, 2):
            for name in ground.SKILLS:
                self.assertFalse(self.attempt(name, seed, controls=lambda *_: Controls()), name)
            self.assertFalse(self.attempt("boost", seed, controls=lambda *_: Controls(throttle=1., boost=True)))
            self.assertFalse(self.attempt("pacing", seed, controls=lambda *_: Controls(throttle=1.)))

    def test_focus_demonstrations_are_reachable_and_end_on_success(self):
        for slot in (0, 1):
            for name in ("boost", "control", "ground_dribble"):
                with self.subTest(slot=slot, name=name):
                    rng = Random(0)
                    task = ground.reset(self.sim, 1, slot, name, rng, .2)
                    trial = Attempt(task)
                    before = self.sim.neural_frame(slot)
                    self.assertFalse(trial.finished)
                    proposal = ground.demonstration(name, before, rng)
                    for i, guide in enumerate(proposal):
                        actions = [Controls(), Controls()]
                        actions[slot] = guide(before)
                        goal = self.sim.step_neural(*actions)
                        after = self.sim.neural_frame(slot)
                        _, won = trial.step(self.sim, before, after, actions[slot], goal or i + 1 == len(proposal))
                        if trial.finished:
                            break
                        before = after
                    self.assertTrue(won)
                    self.assertTrue(trial.finished)
                    self.assertTrue(task.contact)

    def test_boost_pickup_cannot_hide_six_ticks_of_spending(self):
        # Six boost decisions cost 13.33, even with a small pad on that route.
        # Both cars reach the same intercept with a gauge above 18.
        def approach(burst):
            drill = ground.reset(self.sim, 1, 0, "boost", Random(0), 0.)
            before = drill.start
            for i in range(24):
                command = Controls(throttle=1, boost=i < burst)
                fuel = before.me.boost - (20 / 9 if command.boost else 0) + (12 if i == 2 else 0)
                x, y, z = before.me.pos
                car = replace(before.me, pos=(x, y + 78, z), boost=fuel)
                after = replace(before, time=(i + 1) / 15, me=car, touched=i == 23, velocity=(0, 900, 0))
                _, won = drill.step(self.sim, before, after, command, False)
                self.assertGreater(car.boost, 18)
                if i == 17:
                    partial = drill.paid
                before = after
            self.assertAlmostEqual(drill.used, burst * 20 / 9, places=4)
            return partial, won

        conserving, won = approach(5)
        spending, lost = approach(6)
        self.assertTrue(won)
        self.assertFalse(lost)
        self.assertGreater(conserving, spending)

    def test_dropped_ball_breaks_a_difficult_carry_and_recovery_needs_a_new_touch(self):
        task = ground.reset(self.sim, 1, 0, "ground_dribble", Random(3), 1.)
        before = task.start
        for i in range(65):
            x, y, z = before.me.pos
            car = replace(before.me, pos=(x, y + 50, z), vel=(0, 750, 0))
            after = replace(before, me=car, time=(i + 1) / 15, touched=i in (0, 37),
                            ball=(x, y + 80, 93 if i == 11 else 150), velocity=(0, 750, 0))
            # Let the first ball settle on the hood before the first throttle input.
            _, won = task.step(self.sim, before, after, Controls(throttle=int(i % 2)), False)
            if won:
                self.assertGreaterEqual(task.held, 1.4)
                self.assertGreaterEqual(i, 58)
                break
            if 11 <= i < 37:
                self.assertIsNone(task.hold_start)
            before = after
        self.assertTrue(won)

    def test_free_play_progress_is_personal_and_conservation_yields_to_pressure(self):
        for slot in (0, 1):
            start = ground.reset(self.sim, 1, slot, "control", Random(4), 0.).start
            d = start.me.direction
            car = replace(start.me, pos=(0, 0, 17), yaw=d * ground.pi / 2, vel=(0, d * 800, 0))
            before = replace(start, me=car, ball=(0, d * 160, 95), velocity=car.vel)
            after = replace(before, me=replace(car, pos=(0, d * 50, 17)), ball=(0, d * 210, 95))
            score = ground.resource_control
            self.assertEqual(score(before, after, Controls()), 0.)
            self.assertGreater(score(before, replace(after, touched=True), Controls()), 0.)
            self.assertGreater(score(before, after, Controls(), controlled=True), 0.)
            runaway = replace(after, velocity=(0, d * 1850, 0))
            self.assertEqual(score(before, runaway, Controls(), controlled=True), 0.)
            rushing = replace(before, me=replace(car, vel=(0, d * 1650, 0)))
            self.assertLess(score(rushing, after, Controls(boost=True)), 0.)
            rival = replace(start.others[0], pos=(0, d * 700, 17))
            self.assertEqual(score(replace(rushing, others=(rival,)), after, Controls(boost=True)), 0.)
