"""Steer a pass into the moving receiver's lane, or follow a solo wall bank."""
from dataclasses import dataclass, replace
from math import atan2, cos, degrees, dist, hypot, sin
from zlib import crc32

import numpy as np
import RocketSim as rs
import torch
from torch import nn

from academy_feedback import requirements
from academy_finishing import _error, _inputs, _reset
from academy_strikers import _pose
from arena import Controls
from controller import _recover
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["pass_play"]
_LAUNCH, _BURST, _RETURN = 2, 8, 16  # 15 Hz decisions


@dataclass(frozen=True, slots=True)
class Pass:
    steer: float
    chase: float = 0.
    jump: int = 0
    launch: bool = False

    def drive(self, age):
        if age is None:
            return Controls(throttle=1., steer=self.steer)
        if not self.jump:
            return Controls()
        return Controls(throttle=1., steer=self.chase, boost=age <= _BURST,
                        jump=self.jump <= age < self.jump+3)


def _overrun(pos, vel, ball, velocity, direction):
    if (ball[1]-pos[1])*direction < -125.:
        return True
    # A player on the curved wall can arrive slightly above the ball.
    # Do not brake in the middle of a closing intercept.
    height = pos[2]-ball[2]
    if height <= 90. or vel[2] <= 120.:
        return False
    return height > 180. or sum((pos[i]-ball[i])*(vel[i]-velocity[i]) for i in range(3)) >= 0.


def _brake_or_recover(car):
    if not car.grounded:
        return _recover(car)
    # Brake against forward motion. A held reverse pedal would just
    # accelerate down the wrong lane once the car has slowed.
    forward = cos(car.yaw)*car.vel[0] + sin(car.yaw)*car.vel[1]
    return Controls(throttle=-1. if forward > 180. or car.vel[2] > 240. else 0.)


@dataclass(slots=True)
class PassRun:
    """Follow one forecast. Once abandoned, never restart the same chase."""
    line: Pass | None
    solo: bool
    release: int | None = None
    abandoned: bool = False

    def command(self, tick, touched, frame):
        if touched and self.release is None:
            self.release = tick
        age = tick-self.release+1 if self.release is not None else None
        if age is None and tick >= (14 if self.solo else 20):
            self.abandoned = True
        if not self.line and age is None and not self.abandoned:
            return None  # A cold policy still controls its own initial approach.
        if not self.solo:
            return self.line.drive(None) if self.line and age is None and not self.abandoned else Controls()
        car = frame.me
        self.abandoned |= _overrun(car.pos, car.vel, frame.ball, frame.velocity, car.direction)
        if self.line and not self.abandoned:
            if age is None:
                return Controls(1., self.line.steer, boost=self.line.launch and tick < _LAUNCH)
            if age <= _RETURN:
                return self.line.drive(age)
        return _brake_or_recover(car)


def _bank_pose(x):
    frame = _pose(x)
    yaw = frame.me.yaw
    pitch = atan2(x[27], hypot(x[25], x[26]))
    roll = atan2((cos(yaw)*x[29]-sin(yaw)*x[28])*cos(pitch), x[30])
    return replace(frame, me=replace(frame.me, grounded=bool(x[35]), pitch=pitch, roll=roll))


def joint_release(frame, receiver_id, variant):
    """Preview a rolling pass in the intended receiver's moving frame."""
    if variant % 3 == 2:
        return None  # Keep the original ground reception as another candidate.
    mate = next((c for c in frame.others if c.id == receiver_id and not c.demolished), None)
    if mate is None:
        return None
    pace = (1200., 1250.)[variant % 3]
    fx, fy = cos(frame.me.yaw), sin(frame.me.yaw)
    lo, hi = -1., 1.
    best, choice = 180., None
    for _ in range(13):
        turn = (lo+hi)*.5
        arena, sender = _reset(frame)
        outlet = arena.add_car(mate.team)
        outlet.set_state(rs.CarState(pos=rs.Vec(*mate.pos), vel=rs.Vec(*mate.vel),
                                     rot_mat=rs.Angle(yaw=mate.yaw).as_rot_mat(), boost=mate.boost,
                                     is_on_ground=True, wheels_with_contact=(True,)*4))
        outlet.set_controls(_inputs(Controls()))
        car = sender.get_state()
        for _ in range(20):
            sender.set_controls(_inputs(Controls(float(hypot(car.vel.x, car.vel.y) < pace), turn)))
            arena.step(8)
            car, ball = sender.get_state(), arena.ball.get_state()
            dx, dy = ball.pos.x-car.pos.x, ball.pos.y-car.pos.y
            if car.ball_hit_info.is_valid or dx*fx + dy*fy < 0:
                break
        if car.ball_hit_info.is_valid:
            other = outlet.get_state()
            dx, dy = other.pos.x-ball.pos.x, other.pos.y-ball.pos.y
            vx, vy = ball.vel.x-other.vel.x, ball.vel.y-other.vel.y
            error = degrees(atan2(dx*vy-dy*vx, dx*vx+dy*vy))
            if abs(error) < best and hypot(ball.vel.x, ball.vel.y) >= 760. and abs(turn) > .2:
                best, choice = abs(error), (pace, turn)
                if best < .25:
                    break
        else:
            error = fx*dy-fy*dx
        if error > 0:
            lo = turn
        else:
            hi = turn
    return choice


def _team(frame, target, estimate):
    # Measure the release in the runner's moving frame, as the grader does.
    # Simulate the run-up too, since different turns change time to contact.
    d = frame.me.direction
    s = 1 if cos(frame.me.yaw) > 0 else -1
    pos, vel = target
    lo, hi = .21, 1.
    turn = min(.96, max(.25, estimate))
    best, choice = 180., None
    for _ in range(13):
        line = Pass(d*s*turn)
        arena, car = _reset(frame)
        runner = arena.add_car(frame.me.team)
        runner.set_state(rs.CarState(pos=rs.Vec(*pos), vel=rs.Vec(*vel),
                                     rot_mat=rs.Angle(yaw=atan2(vel[1], vel[0])).as_rot_mat(),
                                     boost=40, is_on_ground=True, wheels_with_contact=(True,)*4))
        runner.set_controls(_inputs(Controls(.05)))
        car.set_controls(_inputs(line.drive(None)))
        for tick in range(18):
            arena.step(8)
            c, b = car.get_state(), arena.ball.get_state()
            if c.ball_hit_info.is_valid or d*(b.pos.y-c.pos.y) < -150:
                break
        if c.ball_hit_info.is_valid:
            other = runner.get_state()
            dx, dy = other.pos.x-b.pos.x, other.pos.y-b.pos.y
            vx, vy = b.vel.x-other.vel.x, b.vel.y-other.vel.y
            error = degrees(d*s*atan2(vx*dy-vy*dx, vx*dx+vy*dy))
            if d*b.vel.y > 760. and abs(error) < best:
                best, choice = abs(error), line
                if best < .4:
                    break
        else:
            error = s*(b.pos.x-c.pos.x)
        if error > 0:
            hi = turn
        else:
            lo = turn
        turn = (lo+hi)*.5
    return choice


def _bank_error(frame, line):
    """Preview the release, wall deflection and follow-up with the actual boost limit."""
    arena, car = _reset(frame)
    d, first, bank = frame.me.direction, None, False
    if line.launch:
        car.set_controls(_inputs(Controls(1., line.steer, boost=True)))
        arena.step(_LAUNCH*8)
    car.set_controls(_inputs(line.drive(None)))
    # At the initial range the first six decisions are clear of the ball.
    arena.step((6-_LAUNCH*line.launch)*8)
    ball = arena.ball.get_state()
    for tick in range(6, 14+_RETURN):
        if first is not None:
            age = tick-first
            if age > _RETURN:
                break
            if age in (1, line.jump, line.jump+3, _BURST+1):
                car.set_controls(_inputs(line.drive(age)))
        old = ball
        arena.step(8)
        ball = arena.ball.get_state()
        state = car.get_state()
        info = state.ball_hit_info
        if first is None:
            if tick > 13:
                break
            if info.is_valid:
                if hypot(ball.vel.x, ball.vel.y) < 760. or ball.vel.x*ball.pos.x <= 0:
                    break
                first, touch = tick, info.tick_count_when_hit
        elif info.tick_count_when_hit != touch:
            if bank and tick-first > 4 and ball.vel.y*d > 400.:
                return degrees(_error(ball, d))
            break
        elif _overrun(state.pos.as_tuple(), state.vel.as_tuple(), ball.pos.as_tuple(), ball.vel.as_tuple(), d):
            break  # Never select a forecast the live controller would abandon.
        elif (abs(old.pos.x) > 3800. and old.vel.x*old.pos.x > 0.
              and abs(old.vel.x)-abs(ball.vel.x) > 350.):
            bank = True
    return None


def _bank(frame, choices):
    # Steering into the wall changes the rebound height and timing. Adjust
    # either turn, keeping takeoff time fixed within each local search.
    best, choice, tried = 180., None, {}
    limit = 96

    def preview(steer, chase, jump, launch):
        nonlocal best, choice
        if abs(steer) > 1. or abs(chase) > 1. or len(tried) >= limit:
            return None
        # Round-trip the actual float32 controller labels before forecasting.
        line = Pass(float(np.float32(1.+steer))-1., float(np.float32(1.+chase))-1., jump, launch)
        if line not in tried:
            error = tried[line] = _bank_error(frame, line)
            if error is not None and abs(error) < best:
                best, choice = abs(error), line
        return tried[line]

    for line in choices:
        if len(tried) >= limit or best < 1.1:
            break
        a, b, j, launch = line.steer, line.chase, line.jump, line.launch
        bound = min(best+1., 23.)
        error = preview(a, b, j, launch)
        if error is None or abs(error) > bound:
            continue
        # Estimate the zero crossing locally. A discontinuous change in
        # contact often misses entirely, so verify every correction in physics.
        for da, db in ((.005, 0.), (-.005, 0.), (0., .04), (0., -.04)):
            if best < 1.1 or len(tried) >= limit:
                return choice
            scale = 1.
            changed = preview(a+da, b+db, j, launch)
            for _ in range(3):
                if changed is None or abs(error-changed) < .03 or best < 1.1:
                    break
                scale *= max(-2., min(3., error/(error-changed)))
                test = preview(a+scale*da, b+scale*db, j, launch)
                if test is None or abs(test) >= abs(changed):
                    break
                changed = test
    return choice


# Wall distance, launch pulse, and (release steering, return steering,
# jump delay) proposals. A narrow bank can roll up the curve before takeoff.
# A wide one needs a running start and a jump almost immediately after release.
_BANK_ROUTES = (
    (320., False, ((.37, 0., 8), (.42, 0., 10), (.32, 0., 6), (.34, -.1, 9),
                   (.39, .05, 8), (.44, .1, 10), (.29, -.45, 8))),
    (435., False, ((.57, 1., 9), (.57, .8, 8), (.59, .86, 7), (.555, .87, 9),
                   (.61, .95, 5), (.60, .8, 4), (.625, 1., 5), (.55, .75, 10),
                   (.62, .92, 5), (.55, .75, 9), (.54, 1., 8), (.58, .95, 7))),
    (530., False, ((.29, 0., 2), (.33, .5, 3), (.37, 1., 2), (.35, .5, 4),
                   (.35, .8, 3), (.41, 1., 3), (.37, .8, 3), (.39, .9, 4))),
    (590., True, ((.34, .5, 2), (.38, .75, 3), (.38, .95, 2), (.34, .5, 3),
                  (.34, .75, 3), (.32, -.25, 2))),
    (700., True, ((.42, .5, 4), (.38, .5, 3), (.38, .3, 6), (.42, .5, 5),
                  (.48, 1., 3), (.42, .95, 2), (.38, .75, 2), (.42, .75, 3),
                  (.42, .7, 4), (.38, .5, 5), (.45, .5, 4))),
    (815., True, ((.48, 1., 3), (.42, .5, 4), (.44, .45, 5), (.38, .3, 6),
                  (.45, 1., 2), (.51, 1., 3), (.45, .5, 4), (.49, .7, 4),
                  (.52, .95, 4), (.55, 1., 5), (.48, .8, 3), (.40, .45, 4))),
)


def _routes(frame, variant=0, learned=()):
    side = frame.me.direction*(1 if frame.ball[0] > 0 else -1)
    gap = 4096.-abs(frame.ball[0])
    nearby = sorted(_BANK_ROUTES, key=lambda route: abs(gap-route[0]))[:3]
    yield from learned
    # Shape the remaining search around the closest successful release and
    # takeoff. Preserve distinct wall distances even on sparse checkpoints.
    if learned:
        def distance(turn):
            u, v, j = turn
            return min(abs(u+side*line.steer) + .10*abs(v-side*line.chase)
                       + .02*abs(j-line.jump) for line in learned)

        nearby = [(gap, pulse, sorted(turns, key=distance)) for gap, pulse, turns in nearby]
    for shift in (0., .01, -.01, .02, -.02):
        for _, launch, turns in nearby:
            for u, v, jump in turns:
                yield Pass(-side*(u+shift+.006*variant), side*v, jump, launch)


def demonstrate(frame, variant):
    mate = min((c for c in frame.others if c.team == frame.me.team),
               key=lambda c: dist(frame.ball, c.pos), default=None)
    if mate:
        return _team(frame, (mate.pos, mate.vel), (.55, .70, .40)[variant % 3])
    return _bank(frame, _routes(frame, variant))


def _features(state):
    frame = _pose(state)
    # Car slots 0 and 1 hold teammates. The named outlet is placed
    # ahead of the stationary ball. The supporting car starts behind.
    teammates = [state[i:i+19] for i in (38, 57) if state[i+18] and not state[i+17]]
    if teammates:
        receiver = max(teammates, key=lambda c: c[1])
        target = tuple(p+float(v)*5200 for p, v in zip(frame.me.pos, receiver[:3]))
        velocity = tuple(float(v)*2300 for v in receiver[3:6])
        return frame, (target, velocity), [abs(cos(frame.me.yaw)), abs(target[0]-frame.ball[0])/500.,
                                         velocity[0]*(-1 if cos(frame.me.yaw)>0 else 1)/100.]
    return frame, None, [abs(frame.ball[0])/100., abs(frame.ball[0]-frame.me.pos[0])/100., frame.ball[1]/800.]


class PassAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(2, dtype=torch.long))
        self.register_buffer("entries", torch.zeros(2, 256, 6))
        self.register_buffer("recent", torch.full((2, 256), -1, dtype=torch.long))

    def fit(self, demos, skill, stage):
        counts, entries = self.examples.tolist(), self.entries.cpu().numpy().copy()
        recent = self.recent.cpu().numpy().copy()
        for row in demos:
            if (not row["success"] or row.get("proposals") != 1 or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            if not (x[FAMILY] and x[TASK]):
                continue
            frame, target, features = _features(x)
            mode = int(target is not None)
            key = crc32(x[9:76].tobytes())
            if key in recent[mode]:
                continue
            touches = np.flatnonzero(row["states"][:, 8])
            if not len(touches):
                continue
            hit = int(touches[0])
            inputs = row["actions"]
            if not np.all(inputs[:hit, 1] == inputs[0, 1]):
                continue
            s = 1 if frame.ball[0] > 0 else -1
            jumps = np.flatnonzero(inputs[hit:, 5])
            timing = int(jumps[0])+1 if len(jumps) else 32
            if not mode and inputs[0, 6]:
                # The sign records a short running start. Older checkpoints
                # have only positive delays and retain their unboosted starts.
                timing = -timing
            index = counts[mode] % len(recent[mode])
            entries[mode, index] = [*features, abs(inputs[0, 1]-1.), s*(inputs[hit, 1]-1.), timing]
            recent[mode, index] = key
            counts[mode] += 1
        self.entries.copy_(torch.from_numpy(entries))
        self.recent.copy_(torch.from_numpy(recent))
        self.examples.copy_(self.examples.new_tensor(counts))


def plan_passes(actor, states):
    model = getattr(getattr(actor, "actor", actor), "pass_aim", None)
    if not isinstance(model, PassAim):
        return None
    plans = {}
    for i, x in enumerate(states):
        if not (x[FAMILY] and x[TASK] and x[35]) or x[8] or x[36]:
            continue
        frame, target, features = _features(x)
        mode = int(target is not None)
        plans[i] = PassRun(None, not mode)
        count = int(model.examples[mode])
        if count < 24:
            continue
        bank = model.entries[mode, :count].cpu().numpy()
        order = np.argsort(np.linalg.norm(bank[:, :3]-features, axis=1))
        if target:
            line = _team(frame, target, float(bank[order[:4], 3].mean()))
        else:
            side = 1 if frame.ball[0] > 0 else -1
            # Prefer the controls from successful nearby banks. If a different
            # rebound calls for new timing, also explore other launch angles.
            learned = dict.fromkeys(Pass(-side*float(u), side*float(v), int(abs(j)), bool(j < 0))
                                    for u, v, j in bank[order[:24], 3:])
            line = _bank(frame, _routes(frame, learned=list(learned)[:8]))
        plans[i].line = line
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            if not (x[FAMILY] and x[TASK]) or x[36]:
                del plans[i]
                continue
            run = plans[i]
            cmd = run.command(tick, x[8], _bank_pose(x) if run.solo else None)
            if cmd is None:
                continue
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw, 1.+cmd.roll,
                         cmd.jump, cmd.boost, cmd.handbrake)
    return apply
