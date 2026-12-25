"""Retain verified ceiling drops, then adapt the release to the observed pass."""
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_ceiling import aim
from academy_feedback import requirements
from academy_passing import _bank_pose
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["ceiling_shot"]


def _launch(obs):
    if not (obs[FAMILY] and obs[TASK] and obs[35]) or obs[36] or obs[8] or obs[30] > -.9:
        return None
    f = _bank_pose(obs)
    if f.me.pos[2] < 2000.:
        return None
    dx, dy = (b-c for b, c in zip(f.ball[:2], f.me.pos[:2]))
    lead = dx + f.velocity[0]*(dy-150.) / max(500., f.me.vel[1])
    return f, (dy/150., lead/60., f.velocity[0]/220., f.ball[0]/600.)


class CeilingAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros((), dtype=torch.long))
        self.register_buffer("recent", torch.full((256,), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(256, 7))

    def fit(self, demos, skill, stage):
        count = int(self.examples)
        seen = self.recent.cpu().numpy().copy()
        bank = self.profiles.cpu().numpy().copy()
        for row in demos:
            if (not row["success"] or row["error"] > 2. or row.get("hint") is not None
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            obs = row["states"][0]
            start = _launch(obs)
            stamp = crc32(obs[9:36].tobytes())
            if start is None or stamp in seen:
                continue
            actions = row["actions"]
            dodges = np.flatnonzero(actions[:, 5])
            hits = np.flatnonzero(row["states"][:, 8])
            if len(dodges) != 1 or len(hits) != 1:
                continue
            dodge = int(dodges[0])
            if (not 14 < dodge < hits[0] <= dodge+7 or actions[dodge, 2] != 0.
                    or np.any(actions[:dodge, 6:]) or not np.all(actions[6:11, 3] == actions[7, 3])):
                continue
            index = count % len(seen)
            bank[index] = (*start[1], dodge, actions[7, 0]-1., actions[7, 3]-1.)
            seen[index] = stamp
            count += 1
        self.profiles.copy_(torch.from_numpy(bank))
        self.recent.copy_(torch.from_numpy(seen))
        self.examples.fill_(count)


def _options(bank, features):
    nearest = np.argsort(np.sum((bank[:, :4]-features)**2, axis=1))[:10]
    for i in nearest:
        dodge, throttle, trim = bank[i, 4:]
        yield int(dodge), float(throttle), float(trim)
    # A one-tick shift or a modest change in speed alters where the nose
    # meets the descent. Keep the practiced heading while retiming it.
    for i in nearest[:4]:
        dodge, throttle, trim = bank[i, 4:]
        for dt in (0, -1, 1, -2, 2):
            for change in (-.2, .2, 0., -.4, .4):
                yield int(dodge)+dt, max(-1., min(1., float(throttle)+change)), float(trim)


def plan_ceiling(actor, states):
    model = getattr(getattr(actor, "actor", actor), "ceiling_aim", None)
    if not isinstance(model, CeilingAim) or int(model.examples) < 24:
        return None
    bank = model.profiles[:int(model.examples)].cpu().numpy()
    paths = {}
    for i, obs in enumerate(states):
        start = _launch(obs)
        if start is None:
            continue
        frame, features = start
        path = aim(frame, _options(bank, features))
        if path:
            paths[i] = path
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for obs, action, index in zip(rows, actions, indices, strict=True):
            if index not in paths:
                continue
            if not (obs[FAMILY] and obs[TASK]) or obs[36]:
                del paths[index]
                continue
            if obs[8] or tick >= len(paths[index]):
                del paths[index]
                continue
            cmd = paths[index][tick]
            action[:] = (1.+cmd.throttle, 1., 1.+cmd.pitch, 1.+cmd.yaw, 1., cmd.jump, 0., 0.)
    return apply
