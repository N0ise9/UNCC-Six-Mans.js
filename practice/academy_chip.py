"""Calibrate the pop and chase on successful two-touch practice."""
from binascii import crc32
from functools import cache
from math import atan2, dist, pi, remainder, tau

import numpy as np
import RocketSim as rs
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_finishing import chip_scores
from neural_features import OBJECTIVES
from simulation import _init_field


FAMILY, TASK = OBJECTIVES["chip_shoot"]


def _read(x):
    # Current, team-relative observations only. No arena, seed or grader.
    a = x[:36].astype(np.float64)
    car = a[19:22]*5200.
    return (tuple(car), tuple(a[22:25]*2300.), atan2(a[26], a[25]), a[33]*6.,
            tuple(car+a[9:12]*5200.), tuple(a[12:15]*6000.))


def _features(data, chase=False, offset=0.):
    (x, y, _), (_, speed, _), yaw, spin, (bx, by, z), (vx, vy, vz) = data
    dx, dy = bx-x, by-y
    if chase:
        # Time to return to bumper height under game gravity. Aim to
        # match lateral velocity plus the remaining lateral correction.
        t = (vz + (vz*vz + 2*650.*max(0., z-150.))**.5) / 650.
        heading = atan2(speed, vx+(dx+offset)/max(3/15, t))
        return remainder(heading-yaw, tau), spin, 0.
    # Lead a rolling ball by the closing time to nose contact. The
    # regression learns how far around the ball to start the approach.
    t = max(0., dy-150.) / max(400., speed-vy+100.)
    ahead = max(1., dy+vy*t)
    heading = atan2(ahead, dx+vx*t)
    # Unwind before the pop. Turning all the way across a wide pass
    # gives the second touch no viable approach, even on a fast chase.
    if dy < 400.:
        heading = max(pi/2-.12, min(pi/2+.12, heading))
    # First keep the pop in the outside lane. Only the follow-up cuts inside.
    lane = 1160. if bx > 0 else -1160.
    return remainder(heading-yaw, tau), spin, (bx-lane)/max(1., 5120.-by)*100./ahead


class Chip(nn.Module):
    """Small normal equations and a histogram of observed throttle settings."""

    def __init__(self):
        super().__init__()
        self.register_buffer("moments", torch.zeros((4, 4), dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("powers", torch.zeros(101, dtype=torch.long))
        self.register_buffer("follow", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("recent", torch.full((512,), -1, dtype=torch.long))

    def fit(self, demos, skill, stage):
        # Practice marks the number of proposals. Evaluation trajectories
        # have no such field. Never count duplicated rollouts toward readiness.
        seen = self.recent.cpu().numpy().copy()
        index = int(self.powers.sum())
        samples, pedals, follow = [], [], []
        for row in demos:
            if (not row["success"] or not direct_instructor(row)
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            states, actions = row["states"], row["actions"]
            first = states[0]
            if not (first[FAMILY] and first[TASK] and first[35]) or first[8]:
                continue
            key = crc32(first[9:36].tobytes())
            touches = np.flatnonzero(states[:, 8])
            if key in seen or not len(touches):
                continue
            n = int(touches[0])
            turns = [(*_features(_read(x)), a[1]-1.) for x, a in zip(states[:n], actions[:n])
                     if x[35] and abs(a[1]-1.) < .999]
            if len(turns) < 2 or not 1. < actions[0, 0] <= 2.:
                continue
            samples.extend(turns)
            pedals.append(round(100.*(actions[0, 0]-1.)))
            follow.append((actions[n:, 0].mean()-1., actions[:n, 6].mean(), actions[n:, 6].mean()))
            seen[index % len(seen)] = key
            index += 1
        if not samples:
            return
        m = np.asarray(samples, dtype=np.float64)
        moments = self.moments.cpu().numpy() + m.T @ m
        weights = np.linalg.solve(moments[:3, :3] + 1.e-7*np.eye(3), moments[:3, 3])
        if not np.isfinite(weights).all():
            raise ValueError("Invalid chip steering calibration")
        self.moments.copy_(torch.from_numpy(moments))
        self.weights.copy_(torch.from_numpy(weights))
        self.recent.copy_(torch.from_numpy(seen))
        self.powers.add_(self.powers.new_tensor(np.bincount(pedals, minlength=self.powers.numel())))
        self.follow.add_(self.follow.new_tensor(np.sum(follow, axis=0)))


@cache
def _field():
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def _steer(weights, data, chase, offset):
    command = sum(w*v for w, v in zip(weights, _features(data, chase, offset)))
    return max(-1., min(1., command))


def _forecast(state, weights, pedals, offset):
    arena = _field()
    arena.reset_kickoff(0)
    car = arena.add_car(rs.Team.BLUE)
    try:
        pos, vel, yaw, _, ball, speed = _read(state)
        car.set_state(rs.CarState(pos=rs.Vec(*pos), vel=rs.Vec(*vel),
                                  rot_mat=rs.Angle(yaw=yaw).as_rot_mat(), boost=float(state[34])*100.,
                                  is_on_ground=True, wheels_with_contact=(True,)*4))
        arena.ball.set_state(rs.BallState(pos=rs.Vec(*ball), vel=rs.Vec(*speed),
                                          ang_vel=rs.Vec(*(state[15:18]*6.))))
        chase = free = False
        for _ in range(60):
            c, b = car.get_state(), arena.ball.get_state()
            data = (c.pos.as_tuple(), c.vel.as_tuple(), c.rot_mat.as_angle().yaw, c.ang_vel.z,
                    b.pos.as_tuple(), b.vel.as_tuple())
            throttle, boost = pedals[chase]
            car.set_controls(rs.CarControls(throttle=throttle, boost=boost,
                                            steer=_steer(weights, data, chase, offset)))
            arena.step(8)
            incoming = b.vel
            c, b = car.get_state(), arena.ball.get_state()
            hit = c.ball_hit_info
            if not hit.is_valid or hit.tick_count_when_hit < arena.tick_count-8:
                free |= dist(c.pos.as_tuple(), b.pos.as_tuple()) > 185
            elif free:
                if chase:
                    if (b.vel.y <= 1150 or b.pos.y-pop.pos.y <= 165
                            or dist(incoming.as_tuple(), b.vel.as_tuple()) < 350
                            or dist(incoming.as_tuple()[:2], b.vel.as_tuple()[:2]) < 220):
                        break
                    error = remainder(atan2(b.vel.y, b.vel.x)-atan2(5120.-b.pos.y, -b.pos.x), tau)
                    if abs(error) < .035 and (chip_scores(pop, 1) or not chip_scores(b, 1)):
                        break
                    return error
                if b.vel.z < 200 or abs(data[2]-pi/2) >= .16:
                    break
                pop = b
                chase, free = True, False
    finally:
        arena.remove_car(car)
    return None


def _aim(x, weights, pedals):
    best, line = float("inf"), None
    for pair in pedals:
        cut, last = 0., None
        for _ in range(7):
            error = _forecast(x, weights, pair, cut)
            if error is None:
                break
            if abs(error) < best:
                best, line = abs(error), (pair, cut)
            if best < .006:
                return line
            if last is None:
                step = -10. if error > 0 else 10.
            else:
                slope = (error-last[1])/(cut-last[0])
                step = -error/max(.001, slope)
            last = cut, error
            cut = max(-100., min(100., cut+step))
            if abs(cut-last[0]) < .001:
                break
    return line


def plan_chip(actor, states):
    model = getattr(getattr(actor, "actor", actor), "chip", None)
    if not isinstance(model, Chip) or int(model.powers.sum()) < 24:
        return None
    counts = model.powers.cpu().numpy()
    chase, first_boost, second_boost = (model.follow/counts.sum()).tolist()
    powers = [float(i)/100. for i in np.argsort(-counts)[:6] if counts[i]]
    # Explore an earlier lift off the pedal for unusually wide passes
    # when practice has yet to produce a softer pop.
    for scale in (.8, .65, .45):
        if all(abs(power-scale*powers[0]) > .06 for power in powers):
            powers.append(scale*powers[0])
    pedals = [((power, first_boost > .5), (chase, second_boost > .5)) for power in powers]
    weights = model.weights.tolist()
    lines = {}
    for i, x in enumerate(states):
        if x[FAMILY] and x[TASK] and x[35] and not x[8] and x[10] > 0:
            line = _aim(x, weights, pedals)
            if line:
                lines[i] = line
    if not lines:
        return None
    following = set()

    def drive(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in lines or not (x[FAMILY] and x[TASK] and x[35]):
                continue
            if x[8]:
                following.add(i)
            pair, offset = lines[i]
            chase = i in following
            power, boost = pair[chase]
            action[0], action[6] = 1.+power, boost
            action[1] = 1.+_steer(weights, _read(x), chase, offset)
    return drive
