"""Single-car, closed-loop driving lessons on RocketSim's standard soccar floor."""
from math import atan2, ceil, cos, hypot, isfinite, pi, radians, sin, sqrt
from numbers import Real
from random import Random
from typing import Callable

import numpy as np

from academy_rewards import proficiency
from simulation import _init_field, brake_ticks, release_brake, rs


HZ = 15
TICKS = 120 // HZ
RADIUS = 170
MAX_SPEED = 20
HOLD_TICKS = 120
CHANGE_FRAME = 12  # 0.8 seconds, before even the shortest course could be passed
BANDS = {"straight": (0, 25), "turn": (25, 105), "reverse": (105, 180)}
# Shortest approach, longest approach, speed cap, side-slip cap, yaw rate cap.
PROGRESSION = {2: (550, 4200, 1800, 350, 1.25),
               3: (350, 4600, 2150, 650, 2.75),
               4: (220, 5100, 2300, 1000, 4.5)}


def _axis(rng, half, offset):
    """Place both ends on the flat part of the field with room to turn."""
    return rng.uniform(-half - min(0, offset), half - max(0, offset))


def _deadline(length, offset):
    return ceil(HZ * (length / 1150 + 2.6 + abs(offset) / 2))


def _cutoffs(deadlines, count):
    if deadlines is None:
        return [None] * count
    times = np.asarray(deadlines)
    if (times.shape != (count,) or times.dtype.kind not in "fiu"
            or not np.isfinite(times).all() or (times < 1 / HZ).any()):
        raise ValueError("Supply one finite deadline in seconds per car, at least one frame")
    # Resolve to the last attainable frame at or before the issued time.
    # Compare in seconds so passing a recorded duration back tests it exactly.
    cutoffs = []
    for t in times.tolist():
        frame = round(t * HZ)
        cutoffs.append(frame - int(frame / HZ > t))
    return cutoffs


def _momentum(rng, group, level, fast):
    # Beyond level four only scoring tightens. The physical limits stay put.
    level = min(level, 4)
    shortest, longest, top, slip, spin = PROGRESSION[level]
    # Keep room for a turn or for braking on fast starts. Very short starts
    # stress fine control without requiring a physically impossible stop.
    minimum = max(shortest, 420 if fast else 0, 650 if group != "straight" else 0)
    length = rng.uniform(minimum, 900) if rng.random() < .25 else rng.uniform(900, longest)
    cap = min(2300 if fast else top, sqrt(6000 * (length - 120)))
    mix = rng.random()
    backward = not fast and mix < .05 * level
    if backward:
        cap = min(cap, 1200)
    low = 1200 if fast else 0
    if level == 4 and mix > .65:
        low = min(2125, cap * .95)
    # Sample speed magnitude first. Adding lateral motion must not give the
    # car free extra speed or reduce a fast exam below its longitudinal band.
    speed = rng.uniform(low, cap)
    limit = min(slip, speed * .65, sqrt(max(0., speed**2 - 1200**2)) if fast else speed)
    lateral = rng.uniform(-limit, limit)
    forward = sqrt(max(0., speed**2 - lateral**2))
    return length, -forward if backward else forward, lateral, rng.uniform(-spin, spin)


def _shift(rng, target, bearing):
    # Independent of car behavior. Bend the lateral change slightly near a
    # boundary so even the alternate destination stays on the open floor.
    side = rng.choice((-1, 1))
    distance = rng.uniform(1450, 1850)
    for angle in (90, 75, 105, 60, 120, 45, 135):
        for sign in (side, -side):
            turn = bearing + sign * radians(angle)
            x = target[0] + distance * cos(turn)
            y = target[1] + distance * sin(turn)
            if abs(x) <= 3150 and abs(y) <= 4050:
                return [x, y]
    raise RuntimeError("Unable to place alternate driving target")


class _Attempt:
    # A replacement worker can receive a start serialized before arrival
    # timing was added. Only set the per-attempt value upon reaching it.
    arrival = None

    def __init__(self, rng, group, fast, level, radius, max_speed):
        self.group = group
        self.radius = radius
        self.max_speed = max_speed
        if level == 1:
            length = rng.uniform(900, 3900)
        else:
            length, forward, lateral, spin = _momentum(rng, group, level, fast)
        bearing = rng.uniform(-pi, pi)
        offset = radians(rng.uniform(*BANDS[group])) * rng.choice((-1, 1))
        yaw = bearing - offset
        if level == 1:
            # Preserve the first lesson's RNG stream and checkpoint exams.
            forward = rng.uniform(1200, 2300) if fast else rng.uniform(0, 1200)
            lateral = spin = 0
        dx, dy = length * cos(bearing), length * sin(bearing)
        x, y = _axis(rng, 2700, dx), _axis(rng, 3650, dy)
        self.bearing = bearing
        self.target = [x + dx, y + dy]
        self.targets = [[0, *self.target]]
        self.next_target = 1
        self.deadline = _deadline(length, offset)
        self.hold = None
        self.passed = False
        self.previous = None
        self.path = 0.

        # Keep the seed stream independent of worker count. Only the process
        # running this start allocates its native physics objects.
        self.spawn = (x, y, yaw, forward, lateral, spin)

    def open(self, config):
        x, y, yaw, forward, lateral, spin = self.spawn
        self.hold_breaks = 0
        self.brake_remainder = 0.
        self.arena = rs.Arena(rs.GameMode.SOCCAR, config=config)
        self.arena.set_car_ball_collision(False)
        self.arena.ball.set_state(rs.BallState(pos=rs.Vec(0, 4700, rs.RLConst.BALL_REST_Z)))
        self.car = self.arena.add_car(rs.Team.BLUE)
        self.car.set_state(rs.CarState(
            pos=rs.Vec(x, y, 17),
            vel=rs.Vec(forward * cos(yaw) - lateral * sin(yaw),
                       forward * sin(yaw) + lateral * cos(yaw), 0),
            ang_vel=rs.Vec(0, 0, spin),
            rot_mat=rs.Angle(yaw=yaw).as_rot_mat(), is_on_ground=True,
            wheels_with_contact=(True,) * 4, boost=0))
        self.controls = rs.CarControls()

    def schedule(self, rng, level, redirects, cutoff):
        self.timed = cutoff is not None
        if self.timed:
            self.deadline = cutoff
        frame, origin, bearing = 0, self.target, self.bearing
        for i in range(redirects):
            frame += CHANGE_FRAME if level == 1 and i == 0 else rng.randint(7, 20)
            next_point = _shift(rng, origin, bearing)
            self.targets.append([frame, *next_point])
            bearing = atan2(next_point[1] - origin[1], next_point[0] - origin[0])
            origin = next_point

    def redirect(self, step):
        state = self.car.get_state()
        x, y, _ = state.pos.as_tuple()
        # Close this leg and start the next at the same physical position.
        # The jump between targets must never count as progress by the car.
        self.distance_budget -= hypot(self.target[0] - x, self.target[1] - y)
        self.target = self.targets[self.next_target][1:]
        dx, dy = self.target[0] - x, self.target[1] - y
        self.distance_budget += hypot(dx, dy)
        self.next_target += 1
        self.hold = None
        if self.timed:
            return
        offset = atan2(dy, dx) - state.rot_mat.as_angle().yaw
        self.deadline = step + _deadline(hypot(dx, dy), atan2(sin(offset), cos(offset)))

    def efficiency(self):
        if not self.path:
            return 0.
        x, y = self.previous
        remaining = hypot(self.target[0] - x, self.target[1] - y)
        return min(1., max(0., (self.distance_budget - remaining) / self.path))

    def qualifies(self, state, speed=None):
        x, y, z = state.pos.as_tuple()
        return (state.is_on_ground and z < 50
                and hypot(self.target[0] - x, self.target[1] - y) <= self.radius
                and (hypot(*state.vel.as_tuple()) if speed is None else speed) <= self.max_speed)

    def verify_hold(self, release=TICKS):
        # Between decisions even one invalid tick breaks the continuous hold.
        for tick in range(TICKS):
            if tick == release:
                release_brake(self.car, self.controls)
            self.arena.step(1)
            state = self.car.get_state()
            speed = hypot(*state.vel.as_tuple())
            if not self.qualifies(state, speed):
                self.hold_breaks += 1
                self.hold = None
                if tick < release < TICKS:
                    if release > tick + 1:
                        self.arena.step(release - tick - 1)
                    release_brake(self.car, self.controls)
                    self.arena.step(TICKS - release)
                elif tick + 1 < TICKS:
                    self.arena.step(TICKS - tick - 1)
                return
            self.hold_speed += speed
        self.hold += TICKS
        self.passed = self.hold >= HOLD_TICKS

    def observe(self, row, frames, step=0):
        state = self.car.get_state()
        x, y, _ = state.pos.as_tuple()
        vx, vy, vz = state.vel.as_tuple()
        yaw = state.rot_mat.as_angle().yaw
        c, s = cos(yaw), sin(yaw)
        dx, dy = self.target[0] - x, self.target[1] - y
        if self.previous is None:
            self.distance_budget = hypot(dx, dy)
        else:
            self.path += hypot(x - self.previous[0], y - self.previous[1])
        self.previous = x, y
        row[:] = (dx*c + dy*s, dy*c - dx*s, vx*c + vy*s, vy*c - vx*s, state.ang_vel.z)
        # If the instructor misses a fine stop, its arrival near the final
        # target still makes a better pace reference than a 12-second timeout.
        if (self.next_target == len(self.targets) and self.arrival is None
                and abs(dx) <= 12 and abs(dy) <= 12 and hypot(dx, dy) <= 12
                and hypot(vx, vy, vz) <= 20 and state.is_on_ground):
            self.arrival = step / HZ + HOLD_TICKS / 120
        if self.next_target == len(self.targets) and self.hold is None and self.qualifies(state):
            self.hold = 0
            self.hold_speed = 0.
        if frames is not None:
            frames.append([x, y, yaw, self.controls.throttle, self.controls.steer, hypot(vx, vy, vz)])


def grade_drives(run, benchmark, headings, sample):
    """Assess the same criteria on the same car, after joining all fields."""
    reference, tolerance = benchmark
    times = reference["durations"]
    matched = np.isfinite(times)
    # A missed demonstration can still supply an approach time. If neither
    # is available keep the physical timeout and give no early-finish bonus.
    target = np.where(matched, times, reference["arrival"])
    timed = np.isfinite(target)
    target = np.where(timed, target, run["deadlines"])
    travel = np.maximum(0., target - HOLD_TICKS / 120)
    slack = np.maximum(1., np.ceil(travel * (tolerance - 1) * HZ - 1e-6))
    delta = np.rint((run["elapsed"] - target) * HZ)
    # Meeting the instructor earns 12 of 15 points. One margin faster
    # earns 15. Each decision interval late reduces the award.
    run["pace"] = np.where(timed, np.clip(.8 - .2 * delta / slack, 0., 1.), .8)
    complete = np.isfinite(run["durations"])
    passed, counts = proficiency(
        complete, precision=run["errors"] <= run["radius"], speed=delta <= slack,
        efficiency=run["efficiency"] * tolerance >= reference["efficiency"],
        stability=run["stability"] * tolerance >= 1.)
    groups = {name: [int(passed[headings == name].sum()), totals[1]]
              for name, totals in run["groups"].items()}
    run.update(proficient=passed, proficiency=counts, passed=int(passed.sum()), groups=groups)
    run["trace"]["passed"] = bool(passed[sample])


def run_batch(seed: int, count: int, policy: Callable[[np.ndarray], np.ndarray], *,
              collect=False, retarget=False, fast=False, level: int = 1, radius: float = RADIUS,
              redirects: int | None = None, deadlines: np.ndarray | None = None,
              max_speed: float = MAX_SPEED, fields=None, benchmark=None, practice=False) -> dict:
    """Run a balanced seeded exam, or collect the learner's own practice states.

    The policy sees a fixed (count, 5) float32 array of body-frame target XY,
    velocity XY and yaw rate, and supplies throttle and steer in [-1, 1].
    Finished rows are ignored. The trace includes spawn, then one frame per
    decision with the inputs that led to each frame. Optional transfer tests
    introduce up to two preplanned target changes. Only the final stop counts.
    Every physics tick of the hold must satisfy both radius and max_speed.
    Absolute deadlines in seconds from spawn override all default deadlines.
    Durations include the hold in seconds (infinity on physical failure).
    With a benchmark, passed and groups count only proficient stops. Errors are
    the final ground distances from the target, including misses.

    Elapsed and deadlines are finite seconds on the controller clock. Efficiency
    is net progress toward the active target over the sampled ground path.
    Stability measures unused speed margin during the final uninterrupted
    hold, or zero for a failure. holdBreaks counts failed holds and holdTicks
    reports the current uninterrupted streak at the deadline or completion.
    Collected actions and pre-action holding flags are aligned with the
    states and owners, without padding finished attempts.
    """
    if type(count) is not int or count < 1:
        raise ValueError("Driving requires at least one attempt")
    if type(level) is not int or not 1 <= level <= 7:
        raise ValueError("Driving level must be between 1 and 7")
    if not isinstance(radius, Real) or isinstance(radius, bool) or not isfinite(radius) or radius <= 0:
        raise ValueError("Target radius must be positive and finite")
    if (not isinstance(max_speed, Real) or isinstance(max_speed, bool)
            or not isfinite(max_speed) or max_speed <= 0):
        raise ValueError("Hold speed must be positive and finite")
    if redirects is None:
        redirects = int(bool(retarget))
    if type(redirects) is not int or not 0 <= redirects <= 2:
        raise ValueError("Use zero, one or two target changes")
    cutoffs = _cutoffs(deadlines, count)
    rng = Random(seed)
    labels = list(BANDS) * (count // len(BANDS)) + rng.sample(list(BANDS), count % len(BANDS))
    rng.shuffle(labels)
    sample = rng.randrange(count)
    attempts = [_Attempt(rng, name, fast, level, radius, max_speed) for name in labels]
    # A failed early deadline or a different policy must never shift RNG
    # draws for other cars. Generate every change before asking for controls.
    for run, cutoff in zip(attempts, cutoffs):
        run.schedule(rng, level, redirects, cutoff)
    if fields is not None and hasattr(policy, "shard"):
        result = fields.run(attempts, sample, policy, collect, practice)
    else:
        result = simulate(attempts, sample, policy, collect)
    if benchmark is not None:
        grade_drives(result, benchmark, np.asarray(labels), sample)
    return result


def simulate(attempts, sample, policy, collect):
    """Simulate complete drives, including all 120 hold ticks, in one process."""
    _init_field()
    groups = {name: [0, 0] for name in BANDS}
    count = len(attempts)
    # Only direct playback of pre-pulse Driving uses the original actuator.
    # Mechanics have their own policy and always accept fractional braking.
    native_brake = getattr(policy, "native_brake", False)
    radius, max_speed = attempts[0].radius, attempts[0].max_speed
    config = rs.ArenaConfig(use_custom_broadphase=False)
    for run in attempts:
        run.open(config)
    observation = np.empty((count, 5), dtype=np.float32)
    durations = np.full(count, np.inf)
    errors = np.empty(count)
    frames = []
    if collect:
        states, applied, holding = [], [], []
    active = list(range(count))
    for i, run in enumerate(attempts):
        run.observe(observation[i], frames if i == sample else None)
    step = 0
    while active:
        step += 1
        if collect:
            # Keep the full controller batch until every car has finished.
            # The simulation reuses the observation buffer on the next tick.
            states.append(observation.copy())
        actions = np.asarray(policy(observation), dtype=np.float32)
        if actions.shape != (count, 2) or not np.isfinite(actions).all():
            raise ValueError("Expected one finite throttle and steer pair per driving attempt")
        actions = np.clip(actions, -1, 1)
        if collect:
            applied.append(actions)
            holding.append([run.hold is not None for run in attempts])
        actions = actions.tolist()
        for i in active:
            run = attempts[i]
            run.controls.throttle, run.controls.steer = actions[i]
            run.car.set_controls(run.controls)
            ticks = TICKS
            if not native_brake:
                ticks, run.brake_remainder = brake_ticks(actions[i][0], observation[i, 2], run.brake_remainder)
            if run.hold is None:
                # RocketSim 2.2.1 multi_step retains a reference to every
                # arena on every call. The fields already run in parallel.
                if ticks:
                    run.arena.step(ticks)
                if ticks < TICKS:
                    release_brake(run.car, run.controls)
                    run.arena.step(TICKS - ticks)
            else:
                run.verify_hold(ticks)
            # The trace shows the requested pedal, including fractional brakes.
            run.controls.throttle = actions[i][0]
        continuing = []
        for i in active:
            run = attempts[i]
            if run.next_target < len(run.targets) and step == run.targets[run.next_target][0]:
                run.redirect(step)
            run.observe(observation[i], frames if i == sample else None, step)
            if run.passed or step >= run.deadline:
                if run.next_target < len(run.targets):
                    pos = run.car.get_state().pos
                    _, x, y = run.targets[-1]
                    errors[i] = hypot(x - pos.x, y - pos.y)
                else:
                    errors[i] = hypot(*observation[i, :2])
                if run.passed:
                    durations[i] = step / HZ
            else:
                continuing.append(i)
        active = continuing
    for run in attempts:
        groups[run.group][0] += int(run.passed)
        groups[run.group][1] += 1
    example = attempts[sample]
    trace = {"target": example.targets[-1][1:], "targets": example.targets,
             "frames": frames, "passed": example.passed}
    if len(example.targets) > 1:
        trace.update(initialTarget=example.targets[0][1:], retargetFrame=example.targets[1][0])
    limits = np.array([run.deadline / HZ for run in attempts])
    elapsed = np.minimum(durations, limits)
    if collect:
        # Every car starts on frame zero and runs continuously through its
        # last decision. A single shared mask removes finished rows from all
        # three fields. Ownership is derived from the mask, never used to
        # gather actions during a live policy call.
        lengths = np.rint(elapsed * HZ).astype(np.intp)
        valid = np.arange(step)[:, None] < lengths
        owners = valid.nonzero()[1].astype(np.int32)
        states = np.compress(valid.ravel(), np.concatenate(states), axis=0)
        applied = np.compress(valid.ravel(), np.concatenate(applied), axis=0)
        holding = np.compress(valid.ravel(), np.ravel(holding))
    else:
        states = owners = applied = holding = None
    return {
        "passed": sum(run.passed for run in attempts), "total": count, "groups": groups,
        "trace": trace, "durations": durations, "errors": errors,
        "deadlines": limits, "elapsed": elapsed,
        "holdBreaks": np.array([run.hold_breaks for run in attempts], dtype=np.int32),
        "holdTicks": np.array([run.hold or 0 for run in attempts], dtype=np.int32),
        "arrival": np.array([run.arrival if run.arrival is not None else np.inf for run in attempts]),
        "efficiency": np.array([run.efficiency() for run in attempts]),
        "stability": np.array([max(0., 1 - run.hold_speed / HOLD_TICKS / max_speed)
                               if run.passed else 0. for run in attempts]),
        "radius": radius, "owners": owners, "states": states,
        "actions": applied, "holding": holding,
    }
