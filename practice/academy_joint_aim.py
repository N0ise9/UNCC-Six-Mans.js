"""Learn release and reception together from verified, time-aligned team runs."""
from dataclasses import replace
from math import cos, hypot, sin
from zlib import crc32

import numpy as np
import torch
from torch import nn

import academy_passing
from academy_feedback import requirements
from academy_strikers import _pose
from controller import Controller
from neural_features import OBJECTIVES


SENDER, RECEIVER, COVER = (OBJECTIVES[name] for name in ("joint_pass", "receive_pass", "support_pass"))


def _role(row, role):
    return row[role[0]] and row[role[1]]


def _pair(rows, i):
    """Each arena starts with its sender. Receiver order varies in threes."""
    if not _role(rows[i], SENDER):
        return None
    size = 1 + round(float(rows[i][4])*2)
    if size not in (2, 3) or i+size > len(rows):
        return None
    rest = range(i+1, i+size)
    runners = [j for j in rest if _role(rows[j], RECEIVER)]
    if len(runners) != 1 or any(not _role(rows[j], COVER) for j in rest if j != runners[0]):
        return None
    j = runners[0]
    if any(rows[k][8] or rows[k][36] or not rows[k][35] for k in (i, j)):
        return None
    sender, runner = _pose(rows[i]), _pose(rows[j])
    # Normalize to the incoming line, including mirrored and checking runs.
    x, y = sender.ball[:2]
    dx, dy = x-sender.me.pos[0], y-sender.me.pos[1]
    gap = max(1., hypot(dx, dy))
    dx, dy = dx/gap, dy/gap
    mate = runner.me
    rx, ry = mate.pos[0]-x, mate.pos[1]-y
    c, s = cos(mate.yaw), sin(mate.yaw)
    offset = dx*sin(sender.me.yaw)-dy*cos(sender.me.yaw)
    side = 1 if offset >= 0 else -1
    features = (gap/500., (dx*rx+dy*ry)/500., side*(dx*ry-dy*rx)/300.,
                c*dx+s*dy, side*(s*dx-c*dy), hypot(*mate.vel[:2])/650.,
                hypot(*sender.velocity[:2])/300., hypot(*sender.me.vel[:2])/600.,
                abs(offset), min(1., mate.boost/25.))
    return size, j, sender, mate, features


class JointAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros((), dtype=torch.long))
        self.register_buffer("entries", torch.zeros(512, 13))
        self.register_buffer("recent", torch.full((512,), -1, dtype=torch.long))

    def fit(self, demos, skill, stage):
        count = int(self.examples)
        entries = self.entries.cpu().numpy().copy()
        recent = self.recent.cpu().numpy().copy()
        for row in demos:
            if (not row["success"] or "joint" not in row or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            states = row["states"]
            pair = _pair(states, 0)
            if pair is None:
                continue
            size, runner, _, _, features = pair
            # Require the actual two touches, in order. Corrections and
            # network retries do not carry the original proposal's parameters.
            hits = np.flatnonzero(states[:, 8])
            if len(hits) < 2 or hits[0] % size or hits[1] % size != runner:
                continue
            stamp = crc32(states[:size, 9:38].tobytes())
            if stamp in recent:
                continue
            index = count % len(entries)
            entries[index] = (*features, *row["joint"])
            recent[index] = stamp
            count += 1
        self.entries.copy_(torch.from_numpy(entries))
        self.recent.copy_(torch.from_numpy(recent))
        self.examples.fill_(count)


def _timings(entries, features):
    """Try practiced timing first, then a small local search on a missed catch."""
    order = np.argsort(np.linalg.norm(entries[:, :10]-features, axis=1))
    seen = set()
    for index in order:
        pace, delay, speed = entries[index, 10:]
        profile = float(pace), round(float(delay), 6), float(speed)
        if profile in seen:
            continue
        seen.add(profile)
        yield profile
        if len(seen) >= 16:
            break
    pace, delay, speed = (float(v) for v in entries[order[0], 10:])
    for dt in (-1/15, 1/15, -2/15, 2/15):
        for scale in (1., .8, .6):
            yield pace, max(.1, delay+dt), speed*scale


def _profiles(entries, features):
    # Successful examples can all share one release speed. If none of
    # those catches settles promptly, change the sender's pace as well.
    # Keep the practiced runner timing and verify each pair in physics.
    pool = []
    for profile in _timings(entries, features):
        if len(pool) < 10:
            pool.append(profile)
        yield profile
    pace = pool[0][0]
    for delta in (90., -90., 170., -150.):
        for _, delay, speed in pool:
            yield pace + delta, delay, speed


def plan_teams(actor, states):
    model = getattr(getattr(actor, "actor", actor), "joint_aim", None)
    if not isinstance(model, JointAim) or int(model.examples) < 24:
        return None
    entries = model.entries[:int(model.examples)].cpu().numpy()
    plans = {}
    for i in range(len(states)):
        pair = _pair(states, i)
        if pair is None:
            continue
        size, j, sender, mate, features = pair
        line = academy_passing.plan_joint(sender, mate, _profiles(entries, features))
        if line is None:
            continue
        # Index by original row, never by the shrinking active batch.
        plans[i], plans[j] = (SENDER, line), (RECEIVER, line)
        if size == 3:
            plans[i+1 if j == i+2 else i+2] = COVER, Controller()
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, index in zip(rows, actions, indices, strict=True):
            if index not in plans:
                continue
            role, path = plans[index]
            if not _role(x, role) or x[36]:
                del plans[index]
                continue
            frame = replace(_pose(x), time=tick/15, touched=bool(x[8]))
            cmd = (path.drive(frame, "cover") if role == COVER else
                   path.controls(role == SENDER, tick, frame))
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw, 1.+cmd.roll,
                         cmd.jump, cmd.boost, cmd.handbrake)
    return apply
