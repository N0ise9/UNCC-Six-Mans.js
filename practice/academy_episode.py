"""One fresh 15 Hz Academy mechanics attempt, without any legacy policies."""
from dataclasses import replace
from math import atan2, cos, dist, hypot, isfinite, remainder, sin, sqrt, tau
from random import Random

import numpy as np

from academy_metrics import Precision
from academy_ball import Outcome
from academy_kickoff import kickoff_action
import academy_outlet
import academy_passing
import academy_pancake
import academy_air_control_aim
import academy_flight
import academy_flick
import academy_pinch
import academy_pressure
import academy_intercept
import academy_entry
import academy_carry
import academy_musty
import academy_wall_defense
import academy_resets
import academy_pogo
import academy_ceiling
import academy_trick
import academy_strike
from arena import Controls
from controller import Controller, _recover as precise_recover
import neural_drills
import neural_tactics
from neural_examples import PROPOSALS
from neural_features import CHANNELS, INPUTS, WIDTH, History, commands, pass_role
from neural_joint import FOLLOW_TICKS
from neural_kickoff import kickoff_target
from neural_play import ScriptedTeam
from neural_trials import CoreAttempt
from neural_variation import vary
from neural_watch import SKILLS, _prepare
from simulation import Simulation, rs


def _start(skill, size, seed, difficulty):
    if (skill not in SKILLS or type(size) is not int or size not in (1, 2, 3)
            or (skill == "joint_pass" and size < 2) or type(seed) is not int or seed < 0
            or type(difficulty) not in (float, int) or not 0 <= difficulty <= 1):
        raise ValueError("Invalid Academy mechanics course")
    # Same physics and seeded variation as Watch, preserving full-width Academy
    # seed domains. Never consult the other trainer's status or model files.
    sim, drill, passing, *_ = _prepare(skill, size, seed, difficulty, {}, Simulation(seed, size),
                                     academy=True)
    vary(sim, 0, skill, Random(seed ^ 392081), passing.drill if passing else drill)
    return sim, drill, passing


def _intercept(frame, variant):
    """Cut across an incoming shot and aim for the near-side outlet."""
    me = frame.me
    dx, dy = frame.ball[0] - me.pos[0], frame.ball[1] - me.pos[1]
    vx, vy = frame.velocity[:2]
    gap = max(1., hypot(dx, dy))
    pace = min(2300., hypot(*me.vel[:2]) + 750.)
    eta = max(0., gap - 145.) / max(650., pace - (vx*dx + vy*dy) / gap)
    x, y = frame.ball[0] + vx*eta, frame.ball[1] + vy*eta
    wing = 1 if x > 0 else -1
    offset = wing * (55., 95., 25.)[(variant-1) % 3]
    angle = remainder(atan2(y - me.pos[1], x - me.pos[0] - offset) - me.yaw, tau)
    turn = angle - .07 * me.angular[2]
    return Controls(throttle=1., steer=int(turn > .035) - int(turn < -.035),
                    boost=abs(angle) < .45)


def _recover(frame, variant):
    """Maintain actual analog damping; settle the car along landing momentum."""
    car = frame.me
    if car.grounded:
        return Controls(throttle=1.)
    if variant in (3, 4):
        # Avoid descending onto the ball. Predict the contact-height crossing
        # from currently observed motion; only accelerate after leveling out.
        # This is an instructor candidate, not an action override for Norm.
        base = _recover(frame, 1)
        z, vz = car.pos[2], car.vel[2]
        t = (vz + sqrt(max(0., vz*vz + 1300*max(0., z-160)))) / 650
        bx, by, _ = frame.ball
        vx, vy, _ = frame.velocity
        gap = hypot(bx + vx*t - car.pos[0] - car.vel[0]*t,
                    by + vy*t - car.pos[1] - car.vel[1]*t)
        forward = (bx-car.pos[0])*cos(car.yaw) + (by-car.pos[1])*sin(car.yaw)
        roll, pitch, spin, clearance, lift = ((.35, .30, 2.5, 300, 0.) if variant == 3
                                               else (.7, .4, 4.5, 400, .25))
        ready = abs(car.roll) < roll and abs(car.pitch) < pitch and hypot(*car.angular[:2]) < spin
        if ready and z > 200 and .16 < t < 1.6 and gap < clearance and forward > 0:
            return replace(base, boost=True, pitch=max(base.pitch, lift))
        return base
    if not variant:
        return precise_recover(car)
    c, s = cos(car.yaw), sin(car.yaw)
    wx, wy, wz = car.angular
    slip = remainder(atan2(car.vel[1], car.vel[0]) - car.yaw, tau) if hypot(*car.vel[:2]) > 250 else 0.
    pitch_rate = wx*s - wy*c
    roll_rate = -(wx*c + wy*s) * cos(car.pitch) - wz*sin(car.pitch)
    pk, pd, rk, rd, yk, yd = ((3.4, .8, 3., .55, 2.3, .7),
                              (4., .85, 3.6, .60, 2.8, .85))[(variant-1) % 2]
    def clip(value):
        return max(-1., min(1., value))
    roll = clip(-rk*car.roll - rd*roll_rate)
    # Avoid driving away from level after the actual angular velocity settled.
    if abs(car.roll) < .08 and abs(roll_rate) < .8:
        roll = 0.
    return Controls(throttle=1., pitch=clip(-pk*car.pitch-pd*pitch_rate),
                    roll=roll, yaw=clip(yk*slip-yd*wz))


class _Proposal:
    """Cold-start candidates. Verify the exact inputs in the same simulator."""

    def __init__(self, skill, initial, passing, rng, variant=0):
        self.skill, self.initial, self.passing = skill, initial, passing
        self.variant = variant
        self.driver = Controller()
        if passing:
            self.release_line = academy_passing.joint_release(initial, passing.drill.receiver_id, variant)
        elif skill in ("ground", "direction", "placement"):
            side = 0
            if skill != "ground":
                keeper = min((c for c in initial.others if c.team != initial.me.team), key=lambda c: abs(c.pos[0]))
                side = -initial.me.direction if keeper.pos[0] > 0 else initial.me.direction
            self.line = academy_strike.plan(academy_strike.approach(initial), (8., -.456), 0.,
                                           variant=variant % 3, skill=skill, side=side)
        elif skill in academy_outlet.OUTLETS:
            self.outlet = academy_outlet.demonstrate(initial, variant, skill)
            self.cleared = False
        elif skill in academy_pressure.PRESSURE:
            self.plan = academy_pressure.demonstrate(skill, initial, variant)
        elif skill == "demo":
            self.plan = academy_intercept.demonstrate(initial, variant)
        elif skill in academy_pinch.SKILLS:
            self.plan = academy_pinch.demonstrate(skill, initial, variant)
        elif skill in academy_trick.TRICKS:
            self.plan = academy_trick.demonstrate(skill, initial, variant)
        elif skill in academy_carry.CARRIES:
            self.plan = academy_carry.demonstrate(skill, initial, variant)
        elif skill in academy_musty.MUSTYS:
            self.plan = academy_musty.demonstrate(skill, initial, variant)
        elif skill in ("squishy_save", "backboard_clear"):
            self.plan = academy_wall_defense.plan(skill, initial, variant)
        elif skill == "flip_reset":
            self.plan = academy_resets.single(initial, variant)
        elif skill == "chain_reset":
            self.plan = academy_resets.demonstrate(initial, variant)
        elif skill == "pogo":
            self.plan = academy_pogo.plan(initial, variant)
        elif skill == "doomsee":
            self.plan = neural_drills.MODULES[skill].dish(initial, variant)
        elif skill == "ceiling_shot":
            self.plan = academy_ceiling.plan(initial, variant)
        elif skill in academy_flight.FLIGHTS:
            self.plan = academy_flight.demonstrate(skill, initial, variant)
        elif skill in academy_flick.FLICKS:
            self.plan = academy_flick.demonstrate(skill, initial, variant)
        elif skill in PROPOSALS:
            self.entry = academy_entry.approach(skill, initial, variant)
        elif skill == "pass_play":
            solo = not any(c.team == initial.me.team for c in initial.others)
            self.pass_run = academy_passing.PassRun(academy_passing.demonstrate(initial, variant), solo)
            if self.pass_run.line is None:
                self.plan = neural_tactics.demonstration(skill, initial, rng, variant=variant)
        elif skill == "air_control":
            self.plan = academy_air_control_aim.demonstrate(initial, variant)
        elif skill == "pancake":
            self.plan = academy_pancake.demonstrate(initial, variant)
        elif skill in neural_drills.MODULES:
            module = neural_drills.MODULES[skill]
            self.plan = module.demonstration(skill, initial, rng, variant=variant)
            # Probe an earlier/later transition on fixed sequences. Feedback
            # controllers must still see each frame in its original order.
            if (variant and skill in ("shuffle", "horse_dash", "sonic_flip", "lix_jump", "triple_touch",
                                      "quad_touch", "double_touch") and not any(map(callable, self.plan))):
                edges = [i for i in range(1, len(self.plan)) if self.plan[i] != self.plan[i-1]]
                if edges:
                    i = rng.choice(edges)
                    self.plan = list(self.plan)
                    if variant % 2:
                        self.plan.insert(i, self.plan[i-1])
                    else:
                        self.plan.pop(i-1)

    def command(self, tick, slot, frame):
        if self.passing:
            if slot not in (0, self.passing.drill.outlet):
                return self.driver.drive(frame, "cover")
            return neural_tactics.joint_controls(self.passing, slot, tick, frame, self.variant,
                                                 release_line=self.release_line)
        if self.skill in ("ground", "direction", "placement"):
            if frame.velocity[1]*frame.me.direction > 600:
                return Controls()
            steer, boost = self.line.drive(academy_strike.approach(frame))
            return Controls(throttle=1., steer=steer, boost=boost)
        if self.skill in academy_outlet.OUTLETS:
            self.cleared |= frame.touched
            if self.cleared:
                return Controls()
            if self.outlet:
                return self.outlet.command(tick)
            return _intercept(frame, self.variant+1)
        if self.skill == "pass_play":
            command = self.pass_run.command(tick, frame.touched, frame)
            if command is not None:
                return command
        if self.skill in neural_drills.MODULES:
            if tick >= len(self.plan):
                return Controls()
            command = self.plan[tick]
            return command(frame) if callable(command) else command
        if self.skill in PROPOSALS:
            return self.entry(tick, frame)
        if self.skill == "kickoff":
            return kickoff_action(frame, self.initial, tick, self.variant)
        if self.skill == "recovery":
            return _recover(frame, self.variant)
        return self.driver.drive(frame, "challenge")


def _proposal_labels(command):
    """Encode exactly the controls the instructor proposed on every maneuver."""
    return [*(1. + getattr(command, axis) for axis in CHANNELS[:5]),
            command.jump, command.boost, command.handbrake]


def _choices(values, count):
    """All five controller axes support fractions; jump, boost and handbrake are buttons."""
    a = np.asarray(values)
    if (a.shape != (count, len(CHANNELS)) or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all() or (a < 0).any()
            or (a[:, :5] > 2).any() or (a[:, 5:] > 1).any()):
        raise ValueError("Expected eight valid action indices per learning car")
    if (a[:, 5:] != np.floor(a[:, 5:])).any():
        raise ValueError("Jump, boost and handbrake must remain discrete buttons")
    return a.astype(np.float32, copy=False)


def _core_progress(trial, after):
    """Feedback on learner-caused events before a first complete core result."""
    if trial.skill == "recovery":
        if not trial.righted:
            return 0.  # Angular momentum alone can temporarily level the wheels.
        return .45 * min(1., trial.righted) + .2 * trial.stable + .2 * (
            trial.stable and trial.landing is not None)
    if trial.skill == "kickoff" and trial.contact is not None:
        return .85
    initial = trial.start
    distance = max(1., dist(initial.me.pos, initial.ball))
    # Both closing the gap and moving the car matter on an incoming shot.
    approach = max(0., min(1., dist(initial.me.pos, after.me.pos) / distance,
                          1 - (dist(after.me.pos, after.ball) - 130) / distance))
    return (.12 * trial.adjusted + .08 * trial.accelerated + .10 * trial.launched
            + .12 * trial.aimed + .42 * approach * (trial.adjusted or trial.accelerated))


class _Motion:
    """Measure fuel cost over the actual path and brief reversals of car rotation."""

    def __init__(self):
        self.path = self.fuel = self.reversal = self.turn = 0.
        self.burn_until, self.boosting = 0., False

    def observe(self, before, after, command):
        car, new = before.me, after.me
        if car.demolished or new.demolished:
            return
        self.path += dist(car.pos, new.pos)
        # A pickup can hide fuel spent during a short pulse of boost.
        if command.boost and not self.boosting:
            self.burn_until = before.time + rs.RLConst.BOOST_MIN_TIME
        self.boosting = command.boost
        dt = after.time - before.time
        burn = dt if command.boost else min(dt, max(0., self.burn_until - before.time))
        self.fuel += max(car.boost - new.boost, min(car.boost, burn * rs.RLConst.BOOST_USED_PER_SECOND))
        for old, now in zip(car.angular, new.angular):
            # Wheels settling on the ground can oscillate around zero. Ignore
            # the first 0.1 rad/s on each axis when measuring reversals.
            a, b = max(0., abs(old) - .1), max(0., abs(now) - .1)
            self.turn += a + b
            if old * now < 0:
                self.reversal += 2 * min(a, b)

    def quality(self):
        # Sustained spins and intentional flips are valid in the air. Penalize
        # oscillation rather than requiring every mechanic to end upright.
        return self.path / max(1., self.path + 15*self.fuel), 1 - self.reversal / max(1., self.turn)


def episode(skill: str, size: int, seed: int, difficulty: float, act=None, *, variant=0):
    """Score one attempt. Only act=None permits a scripted demonstration.

    The policy controls slot zero, and every teammate in joint passing.
    Rows are time-major, then Blue slot order. Each uses the current features
    and the same two-decision lookback as the eight-channel policy.
    """
    if variant and act is not None:
        raise ValueError("Instructor variations are restricted to demonstrations")
    run = _attempt(skill, size, seed, difficulty, scripted=act is None, variant=variant)
    choices = None
    while True:
        try:
            states = run.send(choices)
        except StopIteration as finished:
            return finished.value
        choices = _choices(act(states), len(states))


def episodes_batch(args_list, act, *, recordings=None, diagnose=False):
    """Advance independent arenas together, asking the policy once per decision.

    act(states, indices) gets the original indices of active attempts and their
    observations in that order. Joint passing contributes one row per teammate.
    Finished arenas leave the next call, while results retain their input order.
    Optional pose recorders are keyed by original index, separate from policy data.
    """
    if not callable(act):
        raise ValueError("Batched Academy attempts require a policy")
    args_list = list(args_list)
    runs = [_attempt(*args, scripted=False, recording=recordings.get(i) if recordings else None, diagnose=diagnose)
            for i, args in enumerate(args_list)]
    results = [None] * len(runs)
    pending = [(i, next(run)) for i, run in enumerate(runs)]
    while pending:
        indices = [i for i, _ in pending]
        states = np.concatenate([rows for _, rows in pending])
        choices = _choices(act(states, indices), len(states))
        following = []
        start = 0
        for i, rows in pending:
            end = start + len(rows)
            try:
                observations = runs[i].send(choices[start:end])
            except StopIteration as finished:
                results[i] = finished.value
            else:
                following.append((i, observations))
            start = end
        pending = following
    return results


def _attempt(skill, size, seed, difficulty, *, scripted, variant=0, recording=None, diagnose=False):
    """Own the complete physics and grading state of one arena until it finishes."""
    sim, drill, passing = _start(skill, size, seed, difficulty)
    if diagnose:
        from academy_execution import Execution
        evidence = Execution(skill)
        if skill == "recovery":
            sim._arena.set_car_bump_callback(evidence.bump, sim._cars[0].id)
    slots = tuple(range(0, 2*size, 2)) if passing else (0,)
    sim.brake_slots = slots
    histories = [History(pass_role(passing.drill, i) if passing else skill) for i in slots]
    reset = [0] * len(slots)
    motion = [_Motion() for _ in slots]
    rng = Random(f"academy-field/{seed}")
    opponents = ScriptedTeam(rng.choice(("aggressive", "control", "defensive")))
    partners = ScriptedTeam(rng.choice(("control", "defensive")))
    # Keep all legal kickoff spawns intact. Vary how the other team attacks
    # the ball, including a quick flip and a delayed challenge.
    kickoff_delay = rng.choice((None, 0, 0, 1, 2))
    # Increase the frequency of immediate challenges as difficulty rises.
    # Keep delayed and independently driven opponents in the rotation.
    if skill == "kickoff" and kickoff_delay and rng.random() < .75*difficulty:
        kickoff_delay = 0
    length = 90 if drill else 75
    limit = length + (FOLLOW_TICKS if passing else 0)
    states = np.empty((limit, len(slots), INPUTS), np.float32)
    actions = np.empty((limit, len(slots), len(CHANNELS)), np.float32)

    def frames(tick):
        return [sim.neural_frame(i, max(0, length-tick) / 15) for i in range(size*2)]

    start = before = frames(0)
    if recording is not None:
        recording.add(before, Controls())
    trial = CoreAttempt(skill, before[0], record_shot=recording is not None) if not drill and not passing else None
    receiver_id = (passing.drill.receiver_id if passing else
                   drill.task.receiver_id if skill == "pass_play" else None)
    final_pad_y = before[0].me.direction * drill.task.route[-1] if skill == "small_pads" else None
    precision = Precision(skill, before[0], receiver_id=receiver_id, final_pad_y=final_pad_y)
    outcome = Outcome(skill, record=recording is not None)
    proposal_seed = f"demo/{seed}/{variant}" if variant else f"demo/{seed}"
    teacher = _Proposal(skill, before[0], passing, Random(proposal_seed), variant) if scripted else None
    controls = [None] * (2*size)
    progress = credit = 0.
    success = False
    for tick in range(limit):
        # Rounding the normalized launch velocity or position can change the
        # wheel impulse on the curved ramp or the ball on the hood. Keep the first observation at
        # sensor precision until the route is planned. Replay and training
        # rows always retain the usual float32 shape and values.
        planning = tick == 0 and not teacher and (skill in academy_flick.FLICKS or skill in (
            "wall", "squishy_save", "backboard_clear", "air_bump", "double_touch", "triple_touch", "quad_touch",
            "flip_reset", "chain_reset", "musty_wall", "kuxir"))
        for row, slot in enumerate(slots):
            memory = histories[row]
            observed = memory.observe(before[slot], controls[slot], dtype=np.float64 if planning else np.float32)
            states[tick, row, :WIDTH] = observed
            if memory.fresh:
                reset[row] = tick
            prior = max(reset[row], tick-2)
            states[tick, row, WIDTH:] = states[prior, row, :WIDTH]
        if teacher:
            proposals = (teacher.command(tick, i, before[i]) for i in slots)
            choice = [_proposal_labels(c) for c in proposals]
            actions[tick] = _choices(choice, len(slots))
        else:
            # These lessons control one car. At tick zero its lookback is itself.
            observation = np.tile(observed, (1, 2)) if planning else states[tick]
            actions[tick] = yield observation
        controls[1::2] = opponents(before[1::2], tick == 0)
        if not passing and size > 1:
            controls[2::2] = partners(before[2::2], tick == 0)
        if skill == "kickoff" and before[0].kickoff:
            for i in range(1, 2*size):
                if i % 2 and kickoff_delay is None:
                    continue
                delay = kickoff_delay if i % 2 else 0
                controls[i] = (Controls() if tick < delay else
                               kickoff_target(before[i], start[i], (tick-delay)/15) or controls[i])
        if drill and drill.override:
            drill.override(sim, controls, tick)
        # Write learners last. Environmental scripts can never steer them.
        for row, slot in enumerate(slots):
            controls[slot] = commands(actions[tick, row])
        if skill == "recovery":
            goal = sim.step_neural(*controls, recovery=trial)
        elif (skill in ("flip_reset", "chain_reset", "pancake") and not before[0].flip_available
              and dist(before[0].me.pos, before[0].ball) < 800):
            goal = sim.step_neural(*controls, reset_contact=precision.reset_contact)
        else:
            goal = sim.step_neural(*controls)
        after = frames(tick + 1)
        if recording is not None:
            recording.add(after, controls[0])
        done = goal or tick + 1 >= length
        precision.observe(before[0], after[0], controls[0],
                          rival_touched=skill == "challenge" and after[drill.task.rival].touched)
        for m, slot in zip(motion, slots):
            m.observe(before[slot], after[slot], controls[slot])
        if drill:
            change, success = drill.step(sim, before[0], after[0], controls[0], done)
            # Only a verified launch supplies aim. An angled turn needs
            # a native dodge but can earn partial credit on a missed hit.
            if skill in academy_flick.FLICKS:
                if drill.task.angle is None or (skill in ("flick", "delayed_flick") and not success):
                    precision.value = None
            if recording is not None and skill == "air_bump":
                recording.observe_air_bump(drill.task, after[0])
            credit += change
            progress = max(progress, credit)
            done |= drill.finished
        elif passing:
            _, done = passing.step(sim, before[::2], after[::2], controls[::2], done)
            if passing.receiver is not None and not passing.ticks and not goal:
                length = tick + 1 + FOLLOW_TICKS
                done = False
            received = passing.drill.success and passing.receiver == passing.drill.outlet // 2
            # The sender has to find a moving receiver. Require control or a
            # new useful play after that reception, beyond a first deflection.
            success = received and (passing.retained or passing.shot or passing.onward or passing.carried)
            progress = .25 * passing.released + .15 * passing.paid + .30 * received + .1 * passing.cushioned
        else:
            success = trial.observe(sim, 0, controls[0])
            progress = max(progress, _core_progress(trial, after[0]))
            done |= trial.closed
        # Show the physical outcome even if the approach failed a separate
        # requirement. Never treat a setup touch as the intended finish.
        hit = (done and after[0].touched and not any(f.touched for f in after[1:])
               and (skill in ("direction", "redirect", "aerial", "wall", "double_jump", "fast_aerial",
                              "car_control", "powerslide", "speed", "pathing", "boost", "air_control")
                    or (skill == "chip_shoot" and drill.task.finish_flight is not None)
                    or (skill in ("double_touch", "triple_touch", "quad_touch", "backboard")
                        and drill.task.rebound)))
        if outcome.observe(before[0], after[0], size, success, passing, precision, terminal_hit=hit,
                           other_touch=outcome.strike is not None and any(f.touched for f in after[1:])):
            # A completed motion with a failed ball outcome cannot earn a
            # success or become a positive retry or instructor example.
            success, done, progress = False, True, 0.
        if diagnose:
            evidence.observe(sim, drill, passing, trial, before, after, controls[0], success)
        if success or done:
            break
        before = after
    if diagnose and skill == "recovery":
        sim._arena.set_car_bump_callback(None)
    if diagnose:
        outcome.explain(evidence, success)
    if recording is not None and skill == "pass_play" and not success:
        recording.pass_failure = drill.task.pass_failure
    if recording is not None and passing:
        recording.receiver_slot = passing.drill.outlet
        if not success:
            recording.pass_failure = outcome.failure or passing.failure
    if recording is not None and skill == "ground" and trial.flight is not None:
        recording.finish_shot(trial.flight, outcome.failure or trial.shot_failure)
    elif recording is not None and outcome.flight is not None:
        recording.finish_shot(outcome.flight, outcome.failure, outcome.kind)
    error = float(precision.error())
    if not isfinite(error) or error < 0 or not isfinite(progress):
        raise ValueError("Invalid simulated mechanics outcome")
    # In coordinated play a smooth sender cannot cover for a wasteful receiver.
    efficiency, stability = np.min([m.quality() for m in motion], axis=0)
    progress = 1. if success else min(.95, progress)
    return dict(success=bool(success), seconds=after[0].time, progress=progress, error=error,
                **({"precisionObserved": False} if skill in academy_flick.FLICKS and precision.value is None else {}),
                **({"joint": teacher.release_line.params}
                   if teacher and passing and hasattr(teacher.release_line, "params") else {}),
                **({"pin": teacher.plan.pin} if teacher and skill == "pancake" else {}),
                **({"redirectAim": teacher.plan.aim}
                   if teacher and skill == "redirect" and hasattr(teacher.plan, "aim") else {}),
                **({"singleReset": teacher.plan.params} if teacher and skill == "flip_reset"
                   and hasattr(teacher.plan, "params") else {}),
                **({"flickBalance": teacher.plan.balance} if teacher and skill in academy_flick.FLICKS
                   and hasattr(teacher.plan, "balance") else {}),
                **({"flightAim": teacher.plan.aim} if teacher and skill in academy_flight.FLIGHTS else {}),
                **({"boardAim": teacher.plan.aim} if teacher and skill == "backboard"
                   and hasattr(teacher.plan, "aim") else {}),
                **({"trick": teacher.plan.params} if teacher and skill in academy_trick.TRICKS else {}),
                **({"musty": teacher.plan.params} if teacher and skill in academy_musty.MUSTYS else {}),
                **({"chain": teacher.plan.params} if teacher and skill == "chain_reset" else {}),
                **({"reboundCut": teacher.plan[0].cut} if teacher and skill == "trajectory"
                   and teacher.plan and hasattr(teacher.plan[0], "cut") else {}),
                **({"approach": (teacher.line.cut, teacher.line.arc)} if teacher and hasattr(teacher, "line") else {}),
                **({"start": "ground" if start[0].me.grounded else "airborne"} if skill == "wave_dash" else {}),
                **({"checks": evidence.rows, "difficulty": difficulty} if diagnose else {}),
                efficiency=float(efficiency) if progress else 0., stability=float(stability) if progress else 0.,
                states=states[:tick+1].reshape(-1, INPUTS).copy(),
                actions=actions[:tick+1].reshape(-1, len(CHANNELS)).copy())


def demonstration(skill, size, seed, difficulty):
    """Only a verified complete execution may seed the cold-start action pool."""
    result = episode(skill, size, seed, difficulty)
    return result if result["success"] else None
