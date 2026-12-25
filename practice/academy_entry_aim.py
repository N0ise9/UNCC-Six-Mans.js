"""Fetch verified takeoffs and wall entries and retarget them to a new flight."""
from math import atan2, remainder, tau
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


class EntryAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(SKILLS), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(SKILLS), CAPACITY), -1, dtype=torch.long))
        self.register_buffer("poses", torch.zeros(len(SKILLS), CAPACITY, 11))
        self.register_buffer("moves", torch.zeros(len(SKILLS), CAPACITY, TICKS, 6))

    def fit(self, key, demos, skill, stage):
        k = SKILLS.index(key)
        family, task = OBJECTIVES[key]
        count = int(self.examples[k])
        poses, moves, recent = [buf[k].cpu().numpy().copy() for buf in (self.poses, self.moves, self.recent)]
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
            i = count % CAPACITY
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


def _forecast(frame, key, poses, moves):
    sign, features = _design(frame, key)
    distance = np.sum((poses-features)**2, axis=1)
    lines = []
    for i in np.argsort(distance)[:36]:
        if not np.array_equal(poses[i, -2:], features[-2:]):
            continue
        path = [Controls(t, s*sign, p, y*sign, jump=bool(j), boost=bool(b))
                for t, s, p, y, j, b in moves[i].tolist()]
        path, hit, error = _preview(frame, key, None, path)
        if error is not None and abs(error) < 1.4:
            return path
        lines.append((path, hit, error))
    ranked = sorted(lines, key=lambda r: 180. if r[2] is None else abs(r[2]))
    best, choice = 180., None
    for path, hit, error in ranked[:5]:
        adjusted = adjust(frame, key, path, hit, error)
        if adjusted:
            path, _, error = _preview(frame, key, None, adjusted)
        if error is not None and abs(error) < best:
            best, choice = abs(error), path
            if best < 1.4:
                break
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
