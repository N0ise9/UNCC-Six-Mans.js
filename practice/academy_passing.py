"""Steer a pass into the moving receiver's lane, or follow a solo wall bank."""
from dataclasses import dataclass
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
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["pass_play"]


@dataclass(frozen=True, slots=True)
class Pass:
    steer: float
    chase: float = 0.
    jump: int = 0

    def drive(self, age):
        if age is None:
            return Controls(throttle=1., steer=self.steer)
        if not self.jump:
            return Controls()
        return Controls(throttle=1., steer=self.chase, boost=True, jump=self.jump <= age < self.jump+3)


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
    # The receiver is driving straight toward the ball's original
    # position. In the moving frame the pass must lead along that axis.
    d = frame.me.direction
    s = 1 if cos(frame.me.yaw) > 0 else -1
    bearing = atan2(s*(target[0]-frame.ball[0]), d*(target[1]-frame.ball[1]))
    lo, hi = .21, 1.
    turn = min(.96, max(.25, estimate))
    best, choice = 180., None
    for _ in range(13):
        line = Pass(d*s*turn)
        arena, car = _reset(frame)
        car.set_controls(_inputs(line.drive(None)))
        for tick in range(18):
            arena.step(8)
            c, b = car.get_state(), arena.ball.get_state()
            if c.ball_hit_info.is_valid or d*(b.pos.y-c.pos.y) < -150:
                break
        if c.ball_hit_info.is_valid:
            error = degrees(atan2(s*b.vel.x, d*b.vel.y)-bearing)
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
    arena, car = _reset(frame)
    d, first, bank = frame.me.direction, None, False
    car.set_controls(_inputs(line.drive(None)))
    ball = arena.ball.get_state()
    for tick in range(44):
        if first is not None and tick-first in (1, line.jump, line.jump+3):
            car.set_controls(_inputs(line.drive(tick-first)))
        old = ball
        arena.step(8)
        ball = arena.ball.get_state()
        info = car.get_state().ball_hit_info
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
        elif (abs(old.pos.x) > 3800. and old.vel.x*old.pos.x > 0.
              and abs(old.vel.x)-abs(ball.vel.x) > 350.):
            bank = True
    return None


def _bank(frame, choices):
    # Adjust the second run separately. A change of first touch can
    # change both the rebound height and time available for takeoff.
    best, choice = 180., None
    for line in choices:
        error = _bank_error(frame, line)
        if error is None or abs(error) >= best:
            continue
        choice, best = line, abs(error)
        if best < 1.2:
            break
        for step in (.10, -.10, .025, -.025):
            nearby = Pass(line.steer, max(-1., min(1., line.chase+step)), line.jump)
            changed = _bank_error(frame, nearby)
            if changed is None:
                continue
            if abs(changed) < best:
                choice, best = nearby, abs(changed)
            if error*changed < 0:
                u = line.chase + (nearby.chase-line.chase)*error/(error-changed)
                proposal = Pass(line.steer, u, line.jump)
                test = _bank_error(frame, proposal)
                if test is not None and abs(test) < best:
                    choice, best = proposal, abs(test)
            if best < 1.2:
                return choice
    return choice


def demonstrate(frame, variant):
    mate = min((c for c in frame.others if c.team == frame.me.team),
               key=lambda c: dist(frame.ball, c.pos), default=None)
    if mate:
        return _team(frame, mate.pos, (.55, .70, .40)[variant % 3])
    s = frame.me.direction*(1 if frame.ball[0] > 0 else -1)
    # A positive turn after release points back infield.
    gap = 4096.-abs(frame.ball[0])
    modes = [(0., 10), (.5, 4), (1., 8), (.5, 2), (1., 10), (0., 8)]
    if gap > 400:
        modes = modes[1:]+modes[:1]
    return _bank(frame, (Pass(-s*(u+.008*variant), s*v, j)
                         for u in (.35, .4, .45, .3, .5, .25, .55, .375, .425, .325, .475)
                         for v, j in modes))


def _features(state):
    frame = _pose(state)
    # Car slots 0 and 1 hold teammates. The named outlet is placed
    # ahead of the stationary ball. The supporting car starts behind.
    teammates = [state[i:i+19] for i in (38, 57) if state[i+18] and not state[i+17]]
    if teammates:
        receiver = max(teammates, key=lambda c: c[1])
        target = tuple(p+float(v)*5200 for p, v in zip(frame.me.pos, receiver[:3]))
        return frame, target, [abs(cos(frame.me.yaw)), abs(target[0]-frame.ball[0])/500., 0.]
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
    plans, contacts = {}, {}
    for i, x in enumerate(states):
        if not (x[FAMILY] and x[TASK] and x[35]) or x[8] or x[36]:
            continue
        frame, target, features = _features(x)
        mode = int(target is not None)
        count = int(model.examples[mode])
        if count < 24:
            continue
        bank = model.entries[mode, :count].cpu().numpy()
        order = np.argsort(np.linalg.norm(bank[:, :3]-features, axis=1))
        if target:
            line = _team(frame, target, float(bank[order[:4], 3].mean()))
        else:
            side = 1 if frame.ball[0] > 0 else -1
            candidates = dict.fromkeys(Pass(-side*float(u), side*float(v), int(j))
                                       for u, v, j in bank[order, 3:])
            line = _bank(frame, list(candidates)[:36])
        if line:
            plans[i] = line
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            if not (x[FAMILY] and x[TASK]) or x[36] or tick >= 44:
                del plans[i]
                continue
            if x[8]:
                contacts.setdefault(i, tick)
            cmd = plans[i].drive(tick-contacts[i]+1 if i in contacts else None)
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1., 1., 1., cmd.jump, cmd.boost, 0.)
    return apply
