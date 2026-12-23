"""First touches and controlled follow-through in both attacking directions."""
from dataclasses import replace
from math import cos, sin
from random import Random
from unittest import TestCase

from academy_episode import episode
from arena import Controls
from drill_audit import EXTENDED, probe
from neural_drills import Attempt
from neural_examples import Examples
from neural_features import CHANNELS, commands, labels
import neural_ground as ground
from simulation import Simulation


class GroundTests(TestCase):
    def setUp(self):
        self.sim = Simulation(412)

    def attempt(self, name, seed, slot=0, controls=None, demonstration=None):
        sim = self.sim
        rng = Random(seed)
        drill = ground.reset(sim, 1, slot, name, rng, 0.)
        before = sim.neural_frame(slot)
        plan = ground.demonstration(demonstration or name, before, rng) if controls is None else None
        total = 0.
        success = False
        for i in range(len(plan) if plan else 90):
            actions = [Controls(), Controls()]
            if plan:
                actions[slot] = plan[i](before) if callable(plan[i]) else plan[i]
            else:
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
                    self.assertTrue(any(self.attempt(name, n, slot) for n in range(16)))

    def test_varied_starts_do_not_preselect_an_intercept_or_spin_into_a_shot(self):
        for name, command, seed, level in (
            ("speed", "lean", 2, 0.), ("speed", "turn_tap", 1, .5),
            ("pathing", "lean", 1, .5), ("pathing", "wiggleboost", 0, 0.),
            ("placement", "turn", 2, 0.), ("direction", "drift", 0, .5),
            ("save", "drift", 0, 0.), ("save", "turn", 1, .5),
        ):
            with self.subTest(name=name, command=command):
                self.assertFalse(probe(name, 1, seed, level, EXTENDED[command], arena=self.sim))

    def test_full_speed_through_the_approach_counts_after_transferring_momentum(self):
        for slot in (0, 1):
            self.sim.fresh_cars()
            rng = Random(0)
            task = ground.reset(self.sim, 1, slot, "speed", rng, 1.)
            for guide in ground.demonstration("speed", task.start, rng):
                before = self.sim.frame(slot)
                moves = [Controls(), Controls()]
                moves[slot] = guide(before)
                done = self.sim.step_neural(*moves)
                after = self.sim.frame(slot)
                _, won = task.step(self.sim, before, after, moves[slot], done)
                if task.closed:
                    break
            self.assertTrue(won)
            self.assertGreater(ground.hypot(*before.me.vel[:2]), 2150)
            self.assertLess(ground.hypot(*after.me.vel[:2]), 2150)
            self.assertGreater(after.velocity[1] * before.me.direction, 2400)

    def test_speed_races_allow_a_clean_touch_but_still_require_a_fast_approach(self):
        # These head-on challenges previously ended before a car travelling
        # at the speed cap from the first frame could make a clean contact.
        for seed, level in ((68929, .9), (43286, 1.), (485382, 1.)):
            with self.subTest(seed=seed):
                args = ("speed", 1, seed, level)
                example = episode(*args, variant=1)
                self.assertTrue(example["success"])
                self.assertLessEqual(example["error"], 2.)
                self.assertLessEqual(example["seconds"], 1.58 + .2 * level)

                # Reuse the very same turn and throttle without acceleration.
                # A changed starting position alone must not complete the race.
                actions = iter(example["actions"])
                def coast(states):
                    row = next(actions, example["actions"][-1]).copy()
                    row[6] = 0
                    return row[None, :]

                self.assertFalse(episode(*args, coast)["success"])

    def test_slide_exits_under_control_on_varied_approaches(self):
        for seed in range(24, 30):
            row = episode("powerslide", seed % 3 + 1, seed, .5)
            self.assertTrue(row["success"])
            self.assertLess(row["error"], 4.)
            self.assertGreaterEqual(sum(row["actions"][:, 7]), 2)
            self.assertFalse(row["actions"][-1, 7])
            self.assertGreater(row["stability"], .5)

    def test_slide_cannot_be_assembled_from_disconnected_taps_or_a_late_handbrake(self):
        # Keep the instructor's feedback and replace only the handbrake.
        # These separated taps used to pass despite no continuous slide.
        for seed in range(24):
            def replay(brakes):
                self.sim.fresh_cars()
                task = ground.reset(self.sim, 1, 0, "powerslide", Random(seed), .4)
                plan = ground.demonstration("powerslide", task.start, Random(seed))
                for tick, drive in enumerate(plan):
                    before = self.sim.frame(0)
                    command = replace(drive(before), handbrake=tick in brakes)
                    done = self.sim.step_neural(command, Controls())
                    _, passed = task.step(self.sim, before, self.sim.frame(0), command, done)
                    if task.closed or done:
                        return passed
                return False
            self.assertTrue(replay((1, 2, 3, 4)))
            # The old two-decision tap led into a broad boosted half-circle.
            for taps in ((), (0,), (0, 1), (0, 6), (5, 10), (10, 14), (15, 16), range(42)):
                with self.subTest(seed=seed, taps=taps):
                    self.assertFalse(replay(taps))

    def test_slide_needs_sustained_sideslip_before_impact_and_regained_grip(self):
        # Isolate the telemetry checks. Same handbrake and yaw, varying only
        # the sideways component of velocity or the source of the final skid.
        def pivot(slips, *, impact=False, airborne=False, yaw_step=.2, width=310., depth=525.):
            task = ground.reset(self.sim, 1, 0, "powerslide", Random(2), .4)
            car = replace(task.start.me, pos=(0., 0., 17.), vel=(1200., 0., 0.), yaw=0.,
                          angular=(0., 0., 3.), grounded=True)
            old = replace(task.start, me=car, ball=(-500., 1500., 92.))
            task.start = old
            for i, slip in enumerate((0,)*6 + slips, 1):
                yaw = yaw_step*i
                vel = (1200*cos(yaw) + slip*sin(yaw), 1200*sin(yaw) - slip*cos(yaw), 0.)
                me = replace(car, yaw=yaw, vel=vel, pos=(depth*i/10, width*i/10, 17.),
                             grounded=not (airborne and i == 10))
                frame = replace(old, me=me, time=i/15, touched=impact and i == 10)
                task._slide(old, frame, Controls(steer=1, handbrake=i <= 4), .4)
                old = frame
            return task, old

        for slips in ((0, 0, 0, 0), (0, 0, -400, -400), (0, 0, 260, 400), (0, 400, 0, 400)):
            self.assertFalse(pivot(slips)[0].slid)
        skid = (0, 0, 400, 400)
        # Nose beyond 90 degrees while momentum is still going forward.
        self.assertFalse(pivot(skid, yaw_step=.18)[0].slid)
        self.assertFalse(pivot(skid, width=351.)[0].slid)
        self.assertFalse(pivot(skid, depth=601.)[0].slid)
        self.assertFalse(pivot(skid, impact=True)[0].slid)
        self.assertFalse(pivot(skid, airborne=True)[0].slid)
        task, old = pivot(skid)
        self.assertTrue(task.slid)
        self.assertFalse(task.released_slide)
        next_frame = replace(old, time=old.time+1/15)
        task._slide(old, replace(next_frame, touched=True), Controls(), 0.)
        self.assertFalse(task.released_slide)
        task._slide(old, next_frame, Controls(), 0.)
        self.assertTrue(task.released_slide)

    def test_measured_turn_redirects_velocity_before_grip_returns_on_both_sides(self):
        speeds = []
        for seed in range(12):
            slot = seed % 2
            self.sim.fresh_cars()
            task = ground.reset(self.sim, 1, slot, "powerslide", Random(seed), seed/11)
            start = task.start.me
            speeds.append(ground.hypot(*start.vel[:2]))
            for drive in ground.demonstration("powerslide", task.start, Random(seed)):
                before = self.sim.frame(slot)
                moves = [Controls(), Controls()]
                moves[slot] = drive(before)
                done = self.sim.step_neural(*moves)
                after = self.sim.frame(slot)
                task.step(self.sim, before, after, moves[slot], done)
                if task.slid or task.closed:
                    break
            self.assertTrue(task.slid)
            self.assertFalse(after.touched)
            self.assertGreater(self.sim._cars[slot].get_state().handbrake_val, .05)
            self.assertLessEqual(sum(a*b for a, b in zip(start.vel[:2], after.me.vel[:2])), 0)
            dx, dy = (after.me.pos[i]-start.pos[i] for i in (0, 1))
            self.assertLessEqual(abs(dy*cos(start.yaw) - dx*sin(start.yaw)), 350)
            self.assertLessEqual(abs(dx*cos(start.yaw) + dy*sin(start.yaw)), 600)
        self.assertGreater(max(speeds)-min(speeds), 100)

    def test_short_run_up_can_use_a_dodge_and_boost_can_wait_for_alignment(self):
        for seed in range(25, 28):
            speed = episode("speed", seed % 3 + 1, seed, .05, variant=1)
            self.assertTrue(speed["success"])
            self.assertLess(speed["error"], 2.)
            self.assertEqual(sum(speed["actions"][:, 5]), 2)
            boost = episode("boost", seed % 3 + 1, seed, .5, variant=1)
            self.assertTrue(boost["success"])
            self.assertFalse(boost["actions"][0, 6])
            self.assertTrue(any(boost["actions"][:, 6]))
            self.assertLess(boost["error"], 2.)

    def test_flick_lift_follows_the_catch_instead_of_a_fixed_clock(self):
        for name in ground.FLICKS:
            rows = [episode(name, seed % 3 + 1, seed, .5) for seed in range(24, 30)]
            self.assertTrue(any(row["success"] and row["error"] < 2. for row in rows), name)
            lifts = {int(row["actions"][:, 5].argmax()) for row in rows if row["success"]}
            self.assertGreater(min(lifts), 8)
            if name == "flick_45":
                self.assertGreater(len(lifts), 1)

    def test_plain_flick_is_not_a_delayed_or_angled_one(self):
        for variant in ground.FLICKS[1:]:
            for n in (0, 2, 3):
                self.assertFalse(self.attempt(variant, n, demonstration="flick"))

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
                        if callable(guide):
                            guide = guide(before)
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

    def test_unsteered_drives_and_launch_pulses_cannot_substitute_for_a_mechanic(self):
        for seed in (1, 2):
            for name in ground.SKILLS:
                for policy in (lambda *_: Controls(), lambda *_: Controls(throttle=1.),
                               lambda *_: Controls(throttle=1., boost=True),
                               lambda i, _: Controls(throttle=int(i < 2))):
                    self.assertFalse(self.attempt(name, seed, controls=policy), name)

    def test_drifting_balls_require_tracking_instead_of_a_fixed_throttle_rhythm(self):
        for name in ("control", "ground_dribble", "pacing"):
            for slot in (0, 1):
                for seed in range(4):
                    with self.subTest(name=name, slot=slot, seed=seed):
                        for period in (2, 3, 5):
                            self.assertFalse(self.attempt(name, seed, slot, controls=lambda i, _:
                                                          Controls(throttle=int(i % period == 0))))
                        # Even a good throttle controller can't just ignore the
                        # lateral motion on the same starts.
                        rng = Random(seed)
                        task = ground.reset(self.sim, 1, slot, name, rng, 0.)
                        guide = ground.demonstration(name, task.start, rng)[0]
                        self.assertFalse(self.attempt(name, seed, slot, controls=lambda *_:
                                                      replace(guide(self.sim.frame(slot)), steer=0)))
                self.assertTrue(any(self.attempt(name, seed, slot) for seed in range(4)))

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

    def test_boost_approach_varies_burst_and_requires_a_real_release(self):
        durations = set()
        for seed in range(16):
            for slot in (0, 1):
                self.sim.fresh_cars()
                rng = Random(seed)
                drill = ground.reset(self.sim, 1, slot, "boost", rng, 1.)
                before = self.sim.neural_frame(slot)
                burst = []
                for tick, drive in enumerate(ground.demonstration("boost", before, rng)):
                    actions = [Controls(), Controls()]
                    actions[slot] = drive(before)
                    if actions[slot].boost:
                        self.assertGreater(ground._aligned(before.me, before.ball), .99)
                        burst.append(tick)
                    done = self.sim.step_neural(*actions)
                    after = self.sim.neural_frame(slot)
                    _, won = drill.step(self.sim, before, after, actions[slot], done)
                    if drill.closed:
                        break
                    before = after
                self.assertTrue(won and drill.accelerated and not drill.burning)
                self.assertGreater(burst[0], 0)
                self.assertEqual(burst, list(range(burst[0], burst[-1]+1)))
                self.assertLess(burst[-1], tick-1)
                self.assertLessEqual(drill.used, 13.)
                self.assertGreaterEqual(after.me.boost, 18.)
                durations.add(len(burst))
        self.assertGreater(len(durations), 1)

    def test_boost_timed_intercept_survives_challenger_variation(self):
        # A budgeted approach used to tie with an incoming 3v3 challenger,
        # even with every demonstrated burst timing.
        row = episode("boost", 3, 1395, .35)
        self.assertTrue(row["success"])
        self.assertLessEqual(row["error"], 2.)

    def test_boost_pickup_cannot_hide_six_ticks_of_spending(self):
        # Six boost decisions cost 13.33, even with a small pad on that route.
        # Both cars reach the same intercept with a gauge above 18.
        def approach(burst, gain=40):
            drill = ground.reset(self.sim, 1, 0, "boost", Random(0), 0.)
            before = drill.start
            for i in range(24):
                command = Controls(throttle=1, boost=i < burst, steer=-int(i < 2))
                fuel = before.me.boost - (20 / 9 if command.boost else 0) + (12 if i == 2 else 0)
                x, y, z = before.me.pos
                vx, vy, vz = before.me.vel
                car = replace(before.me, pos=(x, y + 78, z), boost=fuel, angular=(0, 0, -int(i < 2)),
                              vel=(vx, vy + gain * int(command.boost), vz))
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
        self.assertFalse(approach(5, gain=0)[1])
        self.assertFalse(approach(0)[1])

    def test_placement_cannot_drift_to_the_open_post_inside_the_net(self):
        for slot in (0, 1):
            for start_x, expected in ((250, False), (300, True)):
                drill = ground.reset(self.sim, 1, slot, "placement", Random(9), 0.)
                d, side = drill.start.me.direction, drill.side
                drill.contact, drill.driving = True, .2  # Earlier legal strike.
                before = replace(drill.start, ball=(side * start_x, d * 5080, 93))
                crossed = replace(before, time=1/15, ball=(side * 330, d * 5180, 93))
                self.assertFalse(drill.step(self.sim, before, crossed, Controls(), False)[1])
                self.assertAlmostEqual(drill.goal_line_x, side * (start_x + .4 * (330 - start_x)))
                scored = replace(crossed, time=2/15, ball=(side * 378, d * 5240, 93),
                                 scores=(1 - slot, slot))
                self.assertEqual(drill.step(self.sim, crossed, scored, Controls(), True)[1], expected)

    def test_carry_requires_real_drive_inputs_after_contact(self):
        for action, expected in ((Controls(throttle=.001), False), (Controls(boost=True), False),
                                 (Controls(throttle=.5), True)):
            task = ground.reset(self.sim, 1, 0, "ground_dribble", Random(3), 0.)
            before = task.start
            for i in range(12):
                car = replace(before.me, pos=(0, i*50, 17), vel=(0, 750, 0), boost=0.)
                after = replace(before, me=car, time=(i+1)/15, touched=i in (0, 6),
                                ball=(0, i*50+30, 150), velocity=car.vel)
                _, won = task.step(self.sim, before, after, action if i else Controls(throttle=1.), False)
                if won:
                    break
                before = after
            self.assertTrue(task.rebalanced)
            self.assertEqual(won, expected)
            if not expected:
                self.assertEqual(task.following, 0.)

    def test_ground_shot_uses_analog_corrections_on_a_crossing_ball(self):
        for seed, size in ((0, 1), (1, 2)):
            row = episode("ground", size, seed, 1., variant=1)
            self.assertTrue(row["success"])
            self.assertLess(row["error"], 2.)
            self.assertGreaterEqual(row["stability"], .5)
            self.assertTrue(any(0 < abs(x - 1.) < 1 for x in row["actions"][:, 1]))

    def test_dropped_ball_breaks_a_difficult_carry_and_recovery_needs_a_new_touch(self):
        task = ground.reset(self.sim, 1, 0, "ground_dribble", Random(3), 1.)
        before = task.start
        for i in range(65):
            x, y, z = before.me.pos
            car = replace(before.me, pos=(x, y + 50, z), vel=(0, 750, 0))
            after = replace(before, me=car, time=(i + 1) / 15, touched=i in (0, 37, 50),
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
