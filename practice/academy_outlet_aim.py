"""Learn the turn into a shot and when to straighten or countersteer."""
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import requirements
from academy_outlet import HOLD, aim, approach
from academy_strikers import _pose
from neural_features import OBJECTIVES


FAMILY, TASK = OBJECTIVES["defense"]


def _design(frame):
    side, t, lead, across = approach(frame)
    # Mirror attacks by the direction we need to cut, independently of
    # which wing is nearest to the ball when it reaches the car.
    wing = 1. if side*lead > 0. else -1.
    return side, np.array([1., across, t-1., side*frame.velocity[0]/700., wing,
                           across*(t-1.), frame.velocity[2]/350., frame.me.boost/100.])


def _sample(row):
    start, actions = row["states"][0], row["actions"]
    if not (start[FAMILY] and start[TASK] and start[35]) or start[8] or start[36]:
        return
    if (not np.all(actions[:, 0] == 2.) or not np.all(actions[:, 6] == 1.)
            or np.any(actions[:, [5, 7]])):
        return
    side, features = _design(_pose(start))
    steer = side*(actions[:, 1]-1.)
    changed = np.flatnonzero(steer != steer[0])
    switch = int(changed[0]) if len(changed) else HOLD
    if switch > HOLD or np.any(steer[switch:] != steer[-1]):
        return
    # Keep steady, released and reversed turns separate. Averaging the
    # latter two leaves the car at the wrong angle for either shot.
    exit_turn = float(steer[-1]) if switch != HOLD else 0.
    return 2*switch+int(exit_turn != 0.), np.append(features, steer[0]), exit_turn


class OutletAim(nn.Module):
    """Bounded sufficient statistics for each observed change of steering."""

    def __init__(self):
        super().__init__()
        modes = 2*(HOLD+1)
        self.register_buffer("examples", torch.tensor(0))
        self.register_buffer("recent", torch.full((512,), -1, dtype=torch.long))
        self.register_buffer("moments", torch.zeros(modes, 9, 9, dtype=torch.float64))
        self.register_buffer("exits", torch.zeros(modes, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(modes, 8, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        count = int(self.examples)
        seen = self.recent.cpu().numpy().copy()
        moments = self.moments.cpu().numpy().copy()
        exits = self.exits.cpu().numpy().copy()
        updated = set()
        for row in demos:
            if (row.get("proposals") != 1 or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            key = crc32(row["states"][0, 9:36].tobytes())
            if key in seen:
                continue
            sample = _sample(row)
            if sample is None:
                continue
            mode, vector, exit_turn = sample
            moments[mode] += np.outer(vector, vector)
            exits[mode] += exit_turn
            seen[count % len(seen)] = key
            count += 1
            updated.add(mode)
        if not updated:
            return
        weights = self.weights.cpu().numpy().copy()
        for mode in updated:
            m = moments[mode]
            weights[mode] = np.linalg.solve(m[:-1, :-1]+.015*np.eye(8), m[:-1, -1])
        if not np.isfinite(weights).all():
            raise ValueError("Invalid defensive steering fit")
        self.examples.fill_(count)
        self.recent.copy_(torch.from_numpy(seen))
        self.moments.copy_(torch.from_numpy(moments))
        self.exits.copy_(torch.from_numpy(exits))
        self.weights.copy_(torch.from_numpy(weights))


def plan_outlets(actor, states):
    model = getattr(getattr(actor, "actor", actor), "outlet", None)
    if not isinstance(model, OutletAim) or int(model.examples) < 24:
        return None
    counts = model.moments[:, 0, 0].cpu().numpy()
    modes = np.flatnonzero(counts)
    modes = modes[np.argsort(-counts[modes])]
    timings = [(int(i)//2, float(model.exits[i])/counts[i]) for i in modes]
    weights = model.weights.cpu().numpy()[modes]
    lines = {}
    for i, x in enumerate(states):
        if not (x[FAMILY] and x[TASK] and x[35]) or x[8] or x[36]:
            continue
        frame = _pose(x)
        if frame.velocity[1] >= -600. or frame.ball[1]-frame.me.pos[1] <= 140.:
            continue
        side, features = _design(frame)
        profiles = ((n, u, turn) for (n, u), turn in zip(timings, weights @ features, strict=True))
        line = aim(frame, side, profiles)
        if line:
            lines[i] = line
    if not lines:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in lines:
                continue
            if tick >= HOLD or x[8] or x[36] or not (x[FAMILY] and x[TASK] and x[35]):
                del lines[i]
                continue
            cmd = lines[i].command(tick)
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1., 1., 1., 0., cmd.boost, 0.)
    return apply
