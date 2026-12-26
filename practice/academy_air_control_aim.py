"""Recover a banked airborne car and line up its nose with a moving ball."""
from dataclasses import replace
from math import atan2, degrees, hypot
from zlib import crc32

import numpy as np
import RocketSim as rs
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_finishing import _field, _inputs
from academy_flight_aim import _start
from arena import Controls
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["air_control"]


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _axes(offset, relative, nose, up, right, spin, roll, lead=1.):
    # With both objects falling together, relative acceleration comes
    # mainly from boost. Aim at the moving intercept, then at the ball.
    gap = max(1., hypot(*offset))
    closing = -_dot(relative, offset)/gap
    eta = ((closing**2 + 2000*max(0., gap-140.))**.5 - closing)/1000.
    point = tuple(a+b*lead*eta for a, b in zip(offset, relative))
    length = max(1., hypot(*point))
    # Each axis needs a correction for aim and one opposing rotation.
    return ((_dot(up, point)/length, _dot(right, spin)),
            (_dot(right, point)/length, -_dot(up, spin)),
            (-roll, _dot(nose, spin)))


def _clip(value):
    return float(np.float32(1. + max(-1., min(1., value))))-1.


def _forecast(frame, gains, delay, lead, override=None, *, reverse=False):
    """Try an approach with the observed momentum and remaining boost."""
    arena = _field()
    for previous in arena.get_cars():
        arena.remove_car(previous)
    arena.reset_kickoff(0)
    m = frame.me
    car = arena.add_car(m.team)
    car.set_state(rs.CarState(pos=rs.Vec(*m.pos), vel=rs.Vec(*m.vel),
                              rot_mat=rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat(),
                              ang_vel=rs.Vec(*m.angular), boost=m.boost, is_on_ground=False,
                              wheels_with_contact=(False,)*4, has_jumped=True, has_double_jumped=True,
                              air_time_since_jump=.3))
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                     ang_vel=rs.Vec(*(frame.spin or (0., 0., 0.)))))
    path = []
    state, ball = car.get_state(), arena.ball.get_state()
    stable = boosts = 0
    corrected = False
    for tick in range(28):
        rot = state.rot_mat
        bank = rot.as_angle().roll
        nose, up, right = rot.forward.as_tuple(), rot.up.as_tuple(), rot.right.as_tuple()
        delta = tuple(a-b for a, b in zip(ball.pos.as_tuple(), state.pos.as_tuple()))
        if override is not None:
            cmd = override[min(tick, len(override)-1)]
        else:
            speed = tuple(a-b for a, b in zip(ball.vel.as_tuple(), state.vel.as_tuple()))
            axes = _axes(delta, speed, nose, up, right, state.ang_vel.as_tuple(), bank, lead)
            pitch, yaw, roll = (_clip(a*x+b*v) for (x, v), (a, b) in zip(axes, gains))
            if reverse and tick < 4:
                # Cross the inverted attitude instead of taking the shorter
                # roll when it would turn the car away from a lateral pass.
                roll = 1. if m.roll > 0. else -1.
            cmd = Controls(pitch=pitch, yaw=yaw, roll=roll, boost=tick >= delay)
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        arena.step(8)
        state, ball = car.get_state(), arena.ball.get_state()
        airborne = not state.is_on_ground and state.pos.z >= 220 and ball.pos.z >= 270
        after = state.rot_mat.as_angle().roll
        corrected |= bool(cmd.roll) and abs(after) < abs(bank)-.03
        if state.ball_hit_info.is_valid:
            across, high = _dot(delta, right), _dot(delta, up)
            error = degrees(atan2(hypot(across, high), _dot(delta, nose)))
            # An impact just below the cutoff can inform a pitch adjustment,
            # but only airborne hits qualify for the selected approach.
            valid = airborne and stable >= 3 and boosts >= 2 and ball.vel.y*m.direction > 550
            return error, valid, path, (across/hypot(*delta), high/hypot(*delta))
        offset = tuple(a-b for a, b in zip(ball.pos.as_tuple(), state.pos.as_tuple()))
        if (corrected and abs(after) < .45 and hypot(*state.ang_vel.as_tuple()) < 2.75
                and _dot(offset, state.rot_mat.forward.as_tuple()) > .93*hypot(*offset)):
            stable += 1
            boosts += int(cmd.boost and state.boost > 0)
        else:
            stable = boosts = 0
        if not airborne or m.direction*(state.pos.y-ball.pos.y) > 150:
            break
    return 180., False, path, (0., 0.)


def _approaches(frame, gains, launch):
    # Try the usual burn first, including the locally learned timing.
    for lead in (1., 1.25, .8, 1.5, .6):
        for delay in dict.fromkeys((launch, 5, 7, 3, 9, 11)):
            yield gains, delay, lead, False
    # A one-tick difference changes the contact edge on a fast cross.
    for lead in (1., 1.25, .8, 1.5):
        for delay in (6, 8, 4, 10, 12, 2):
            yield gains, delay, lead, False
    if abs(frame.me.roll) > 2.:
        # Near inversion either direction may be useful. Try the other
        # roll and, if spin persists at contact, brake pitch and yaw sooner.
        damped = [(a, b*1.2 if i < 2 else b) for i, (a, b) in enumerate(gains)]
        for feedback in (gains, damped):
            for lead in (1., 1.25, 1.1, 1.2, 1.3, .8):
                for delay in (7, 8, 9, 6, 5, 10, 11):
                    yield feedback, delay, lead, True


def _plan(frame, gains, launch):
    best = float("inf")
    nearest = None

    def candidates():
        yield from _approaches(frame, gains, launch)
        # Fine changes in lead can move impact to the other side of a
        # physics tick. Refine only the best approach if still outside aim.
        if nearest is not None:
            control, delay, center, reverse = nearest
            for delta in (.01, -.01, .02, -.02, .04, -.04):
                yield control, delay, center+delta, reverse

    for feedback, delay, lead, reverse in candidates():
        error, valid, path, residual = _forecast(frame, feedback, delay, lead, reverse=reverse)
        score = error + 200*(not valid)
        if score < best:
            best, choice = score, path
            nearest = feedback, delay, lead, reverse
            if best < 1.15:
                return choice
        if error > 20 or len(path) < 4:
            continue
        # Trim one analog pitch/yaw command before impact. Account for
        # how long the changed angular velocity acts before contact.
        for early in (3, 4, 5, 6):
            if early > len(path):
                break
            trial, (across, high) = path.copy(), residual
            for _ in range(2):
                cmd = trial[-early]
                trial[-early] = replace(cmd, pitch=_clip(cmd.pitch + high*18/(early-1)),
                                        yaw=_clip(cmd.yaw + across*23/(early-1)))
                error, valid, adjusted, (across, high) = _forecast(frame, feedback, delay, lead, trial)
                score = error + 200*(not valid)
                if score < best:
                    best, choice = score, adjusted
                    nearest = feedback, delay, lead, reverse
                    if best < 1.15:
                        return choice
                if error > 20:
                    break
            if best < 1.25:
                return choice
    return choice


def demonstrate(frame, variant):
    return _plan(frame, ((7., .68), (7., .68), (4.5, .62)), (5, 3, 7)[variant % 3])


class AirControlAim(nn.Module):
    """Fit attitude feedback from verified controls, with no stored flights."""
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros((), dtype=torch.long))
        self.register_buffer("recent", torch.full((512,), -1, dtype=torch.long))
        self.register_buffer("moments", torch.zeros(3, 3, 3, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(3, 2, dtype=torch.float64))
        self.register_buffer("launches", torch.zeros(28, dtype=torch.long))

    def fit(self, demos, skill, stage):
        count = int(self.examples)
        recent = self.recent.cpu().numpy().copy()
        launches = self.launches.cpu().numpy().copy()
        samples = []
        for row in demos:
            if (not direct_instructor(row) or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"]
            if _start(x[0], "air_control") is None:
                continue
            stamp = crc32(x[0, 9:36].tobytes())
            burn = np.flatnonzero(row["actions"][:, 6])
            if stamp in recent or not len(burn) or burn[0] >= len(launches):
                continue
            # Exclude terminal corrections. Fit only the observed approach.
            for obs, cmd in zip(x[:-6], row["actions"][:-6], strict=True):
                forward = obs[25:28].astype(float)
                up = obs[28:31].astype(float)
                right = (up[1]*forward[2]-up[2]*forward[1], up[2]*forward[0]-up[0]*forward[2],
                         up[0]*forward[1]-up[1]*forward[0])
                roll = atan2(forward[0]*up[1]-forward[1]*up[0], up[2])
                relative = obs[12:15]*6000. - obs[22:25]*2300.
                axes = _axes(obs[9:12]*5200., relative, forward, up, right, obs[31:34]*6., roll)
                samples.append([(*axis, value-1.) for axis, value in zip(axes, cmd[2:5])])
            recent[count % len(recent)] = stamp
            count += 1
            launches[burn[0]] += 1
        if not samples:
            return
        moments = self.moments.cpu().numpy().copy()
        weights = self.weights.cpu().numpy().copy()
        for i, observations in enumerate(np.asarray(samples).transpose(1, 0, 2)):
            # Saturated controls only bound the gain. Do not train the fit
            # to treat full stick as the exact correction that was needed.
            rows = observations[np.abs(observations[:, 2]) < .999]
            moments[i] += rows.T @ rows
            weights[i] = np.linalg.solve(moments[i, :2, :2]+1.e-6*np.eye(2), moments[i, :2, 2])
        if not np.isfinite(weights).all():
            raise ValueError("Invalid airborne control fit")
        self.moments.copy_(torch.from_numpy(moments))
        self.weights.copy_(torch.from_numpy(weights))
        self.recent.copy_(torch.from_numpy(recent))
        self.launches.copy_(torch.from_numpy(launches))
        self.examples.fill_(count)


def plan_air_control(actor, states):
    model = getattr(getattr(actor, "actor", actor), "air_control_aim", None)
    if not isinstance(model, AirControlAim) or int(model.examples) < 24:
        return None
    weights = model.weights.tolist()
    launch = int(model.launches.argmax())
    paths = {}
    for i, x in enumerate(states):
        frame = _start(x, "air_control")
        if frame is not None:
            paths[i] = _plan(frame, weights, launch)
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for row, action, index in zip(rows, actions, indices, strict=True):
            if index not in paths:
                continue
            path = paths[index]
            if not (row[FAMILY] and row[TASK]) or row[35] or row[36] or row[8] or tick >= len(path):
                del paths[index]
                continue
            cmd = path[tick]
            action[:] = (1., 1., 1.+cmd.pitch, 1.+cmd.yaw, 1.+cmd.roll, 0., cmd.boost, 0.)
    return apply
