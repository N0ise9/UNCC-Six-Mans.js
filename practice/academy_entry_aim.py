"""Fetch verified takeoffs and wall entries and retarget them to a new flight."""
from dataclasses import replace
from math import atan2, cos, hypot, remainder, sin, tau
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_entry import _preview, adjust
from academy_feedback import requirements
from academy_passing import _bank_pose
from arena import Controls
from neural_features import OBJECTIVES


SKILLS = ("aerial", "wall")
CAPACITY, TICKS = 256, 36


def _design(frame, skill):
    m = frame.me
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    dx, dy = x-m.pos[0], y-m.pos[1]
    t = min(1.5, max(.2, (dy-120.)/max(650., m.vel[1]-vy+500.)))
    heading = remainder(atan2(dy+t*vy, dx+t*vx)-m.yaw, tau)
    if skill == "wall":
        sign = 1 if x > 0 else -1
    else:
        sign = 1 if heading > 0 else -1
    features = (3.*sign*heading, m.pitch*2., dy/500., (z-m.pos[2])/250.,
                sign*(dx+t*(vx-m.vel[0]))/250., sign*vx/350., (vz-m.vel[2])/400.,
                (m.vel[1]-vy)/450., sign*x/2000., 3.*(z < 260.), 3.*m.grounded)
    return sign, features


def _bands(poses):
    """Distinguish airborne, rising from the floor, and short or high launches."""
    return np.where(poses[:, -1] == 0, 0, np.where(poses[:, -2] != 0, 1,
                    np.where(poses[:, 3] < 3.5, 2, 3)))


def _slot(count, bands, band):
    if count < len(bands):
        return count
    # Reserve a share for each start type actually encountered. Keep the
    # original fixed-size checkpoint and cycle within the selected group.
    sizes = np.bincount(bands, minlength=4)
    donor = sizes.argmax() if sizes[band] < len(bands)//4 else band
    candidates = np.flatnonzero(bands == donor)
    return candidates[count % len(candidates)]


class EntryAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(SKILLS), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(SKILLS), CAPACITY), -1, dtype=torch.long))
        self.register_buffer("poses", torch.zeros(len(SKILLS), CAPACITY, 11))
        self.register_buffer("moves", torch.zeros(len(SKILLS), CAPACITY, TICKS, 6))

    def needs_airborne(self):
        """An older checkpoint may have replaced every midair approach."""
        n = min(int(self.examples[0]), CAPACITY)
        return int((self.poses[0, :n, -1] == 0.).sum()) < CAPACITY//4

    def fit(self, key, demos, skill, stage):
        k = SKILLS.index(key)
        family, task = OBJECTIVES[key]
        count = int(self.examples[k])
        poses, moves, recent = [buf[k].cpu().numpy().copy() for buf in (self.poses, self.moves, self.recent)]
        bands = _bands(poses)
        for row in demos:
            if (not row["success"] or row["error"] > 2. or not all(requirements(
                    skill, stage, row["error"], row["seconds"], row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            if not (x[family] and x[task]) or x[8] or x[36]:
                continue
            stamp = crc32(x[9:36].tobytes())
            if stamp in recent:
                continue
            commands = row["actions"]
            if len(commands) > TICKS or np.any(commands[:, 4] != 1.) or np.any(commands[:, 7]):
                continue
            sign, features = _design(_bank_pose(x), key)
            band = _bands(np.asarray([features]))[0]
            i = _slot(count, bands, band)
            bands[i] = band
            recent[i], poses[i] = stamp, features
            # Retain only control inputs, mirrored across the upfield axis.
            # The new field supplies all positions, velocities and predictions.
            moves[i] = (1., 0., 0., 0., 0., 1.)
            moves[i, :len(commands), :4] = (commands[:, :4]-1.)*(1., sign, 1., sign)
            moves[i, :len(commands), 4:] = commands[:, 5:7]
            count += 1
        for buf, values in ((self.poses, poses), (self.moves, moves), (self.recent, recent)):
            buf[k].copy_(torch.from_numpy(values))
        self.examples[k] = count


def _axis(value):
    return float(np.float32(1.+max(-1., min(1., value))))-1.


def _crossing(frame, path, launch, lead):
    """Retarget a learned launch to the crossing point, including lateral inertia."""
    second = next((i for i in range(launch+1, len(path))
                   if path[i].jump and not path[i-1].jump), None)
    if second is None:
        return None

    def pilot(tick, state):
        car = state.me
        dx, dy, dz = (b-c for b, c in zip(state.ball, car.pos))
        vx, vy, vz = state.velocity
        cmd = path[min(tick, len(path)-1)]
        if tick < launch:
            t = lead-state.time
            turn = remainder(atan2(dy+vy*t, dx+vx*t)-car.yaw, tau)
            return replace(cmd, steer=_axis(6.*turn-.4*car.angular[2]))
        if tick in (second-1, second):
            return cmd
        # After the jump the two bodies share gravity. Aim boost through
        # the remaining displacement, reserving space for nose contact.
        vx, vy, vz = vx-car.vel[0], vy-car.vel[1], vz-car.vel[2]
        t = .06
        while t < 1.85 and hypot(dx+vx*t, dy+vy*t, dz+vz*t) > 110.+480.*t*t:
            t += .03
        x, y, z = dx+vx*t, dy+vy*t, dz+vz*t
        wx, wy, wz = car.angular
        yaw = remainder(atan2(y, x)-car.yaw, tau)-.2*wz
        pitch = atan2(z, hypot(x, y))-car.pitch-.2*(wx*sin(car.yaw)-wy*cos(car.yaw))
        return replace(cmd, yaw=_axis(7.*yaw),
                       pitch=cmd.pitch if tick < second else _axis(7.*pitch))

    return _preview(frame, "aerial", pilot)


def _retime(frame, launches, choice, best):
    """Adapt a practiced ascent when the approach is too fast for the climb."""
    first = min(launches)
    ascent = launches[first][first:]
    # Early boost commits horizontal momentum while the nose is still low.
    # Try coasting or braking through the run-up and delaying boost until
    # the nose rises. Keep the actual jump, release and dodge inputs.
    lines = []
    for throttle, delay in ((-1., 0), (0., 0), (0., 3), (1., 5), (0., 5)):
        climb = [replace(c, boost=False) if i < delay else c for i, c in enumerate(ascent)]
        for ticks in (2, 3, 4, 1, 5, 6):
            path = [Controls(throttle)]*ticks + climb
            for lead in ((1.35, 1., 1.85) if throttle < 0 else (.85, 1.25, 1.8)):
                line = _crossing(frame, path, ticks, lead)
                if line is None or line[2] is None:
                    continue
                if abs(line[2]) < 1.4:
                    return line[0]
                lines.append(line)
        if lines and min(abs(line[2]) for line in lines) < 8:
            path, hit, error = min(lines, key=lambda line: abs(line[2]))
            adjusted = adjust(frame, "aerial", path, hit, error)
            if adjusted:
                path, _, error = _preview(frame, "aerial", None, adjusted)
            if error is not None and abs(error) < best:
                choice, best = path, abs(error)
                if best < 1.4:
                    return choice
            lines.clear()
    for path, hit, error in sorted(lines, key=lambda line: abs(line[2]))[:3]:
        adjusted = adjust(frame, "aerial", path, hit, error)
        if adjusted:
            path, _, error = _preview(frame, "aerial", None, adjusted)
        if error is not None and abs(error) < best:
            choice, best = path, abs(error)
            if best < 1.4:
                break
    return choice


def _wall_variants(lines):
    """Change entry speed before the curve, or when to leave a moving wall ball."""
    for path, hit, _ in lines[:4]:
        jump = next((t for t, cmd in enumerate(path) if cmd.jump), None)
        if jump is not None:
            for delta in (-2, -1, 1, 2):
                yield [replace(cmd, jump=t >= jump+delta) for t, cmd in enumerate(path)]
        for start in (0, 3, 6):
            if start+3 >= hit:
                continue
            for turn in (-1., 0., 1.):
                trial = path.copy()
                for t in range(start, start+3):
                    trial[t] = replace(trial[t], steer=turn, boost=not trial[t].boost)
                yield trial


def _forecast(frame, key, poses, moves):
    if key == "wall":
        from academy_wall_entry import ramp_pose, refine_wall
        frame = ramp_pose(frame)
    sign, features = _design(frame, key)
    distance = np.sum((poses-features)**2, axis=1)
    lines = []
    launches = {}
    matches = np.flatnonzero(np.all(poses[:, -2:] == features[-2:], axis=1))
    for i in matches[np.argsort(distance[matches])[:36]]:
        path = [Controls(t, s*sign, p, y*sign, jump=bool(j), boost=bool(b))
                for t, s, p, y, j, b in moves[i].tolist()]
        if key == "aerial" and frame.me.grounded and frame.ball[2] >= 260.:
            launch = next((t for t, cmd in enumerate(path) if cmd.jump), None)
            if launch is not None:
                launches.setdefault(launch, path)
        path, hit, error = _preview(frame, key, None, path)
        if error is not None and abs(error) < 1.4:
            return path
        lines.append((path, hit, error))
    if launches:
        # Sparse banks often contain only immediate launches. Move a
        # practiced jump later or earlier to give the car turning room.
        first = min(launches)
        ascent = launches[first][first:]
        for ticks in (0, 2, 3, 4, 5):
            launches.setdefault(ticks, [Controls(.4)]*ticks + ascent)
    for launch, path in launches.items():
        for lead in ((1.35, 1.0, 1.85) if launch else (1.35,)):
            line = _crossing(frame, path, launch, lead)
            if line:
                lines.append(line)
    ranked = sorted(lines, key=lambda r: 180. if r[2] is None else abs(r[2]))
    best, choice = 180., None
    for path, hit, error in ranked[:5]:
        adjusted = adjust(frame, key, path, hit, error)
        if adjusted:
            path, _, error = _preview(frame, key, None, adjusted)
        if error is not None and abs(error) < best:
            best, choice = abs(error), path
            if best < 1.4:
                return choice
    if launches and best > 1.4:
        return _retime(frame, launches, choice, best)
    if key == "wall":
        changed = [_preview(frame, key, None, path) for path in _wall_variants(ranked)]
        trials = sorted((r for r in changed if r[2] is not None), key=lambda r: abs(r[2]))
        for path, hit, error in trials[:3]:
            adjusted = adjust(frame, key, path, hit, error)
            if adjusted:
                path, _, error = _preview(frame, key, None, adjusted)
            if error is not None and abs(error) < best:
                best, choice = abs(error), path
                if best < 1.4:
                    break
        if ranked and best >= 1.4:
            choice = refine_wall(frame, ranked, choice, best)
    return choice


def plan_entries(actor, states):
    model = getattr(getattr(actor, "actor", actor), "entry_aim", None)
    if not isinstance(model, EntryAim):
        return None
    plans = {}
    for k, key in enumerate(SKILLS):
        count = int(model.examples[k])
        if count < 24:
            continue
        family, task = OBJECTIVES[key]
        poses, moves = (buf[k, :count].cpu().numpy() for buf in (model.poses, model.moves))
        for i, x in enumerate(states):
            if not (x[family] and x[task]) or x[8] or x[36]:
                continue
            path = _forecast(_bank_pose(x), key, poses, moves)
            if path:
                plans[i] = family, task, path
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            family, task, path = plans[i]
            if not (x[family] and x[task]) or x[8] or x[36] or tick >= len(path):
                del plans[i]
                continue
            cmd = path[tick]
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw, 1., cmd.jump, cmd.boost, 0.)
    return apply
