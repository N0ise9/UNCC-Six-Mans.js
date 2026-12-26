"""Learn the turn into a shot and when to straighten or countersteer."""
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_outlet import HOLD, OUTLETS, aim, approach
from academy_strikers import _pose
from neural_features import OBJECTIVES


TURN_MODES = 2*(HOLD+1)
MODELS = dict(zip(OUTLETS, ("outlet", "save_aim", "low_save_aim"), strict=True))


def _design(frame):
    side, t, lead, across = approach(frame)
    # Mirror attacks by the direction we need to cut, independently of
    # which wing is nearest to the ball when it reaches the car.
    wing = 1. if side*lead > 0. else -1.
    return side, np.array([1., across, t-1., side*frame.velocity[0]/700., wing,
                           across*(t-1.), frame.velocity[2]/350., frame.me.boost/100.])


def _sample(row, key):
    start, actions = row["states"][0], row["actions"]
    family, task = OBJECTIVES[key]
    if not (start[family] and start[task] and start[35]) or start[8] or start[36]:
        return
    # Save continues after the hit. Its safety window is mandatory for
    # credit but the controls during that interval did not aim the shot.
    contacts = np.flatnonzero(row["states"][:, 8])
    if len(contacts):
        actions = actions[:contacts[0]]
    if (not len(actions) or not np.all(actions[:, 0] == 2.) or np.any(actions[:, 7])
            or not np.all(actions[:, 6] == (key != "low_boost_save"))):
        return
    frame = _pose(start)
    side, features = _design(frame)
    timing = 0
    jump = np.flatnonzero(actions[:, 5])
    if len(jump):
        timing = 1 + round(15*approach(frame)[1]) - int(jump[0])
        if key != "save" or not 1 <= timing <= 7 or not np.all(actions[jump[0]:, 5]):
            return
    steer = side*(actions[:, 1]-1.)
    changed = np.flatnonzero(steer != steer[0])
    switch = int(changed[0]) if len(changed) else HOLD
    if switch > HOLD or np.any(steer[switch:] != steer[-1]):
        return
    # Keep steady, released and reversed turns separate. Averaging the
    # latter two leaves the car at the wrong angle for either shot.
    exit_turn = float(steer[-1]) if switch != HOLD else 0.
    mode = timing*TURN_MODES + 2*switch + int(exit_turn != 0.)
    return mode, np.append(features, steer[0]), exit_turn


class OutletAim(nn.Module):
    """Bounded sufficient statistics for each observed change of steering."""

    def __init__(self, key="defense"):
        super().__init__()
        self.key = key
        modes = TURN_MODES * (8 if key == "save" else 1)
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
            if (not direct_instructor(row) or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            key = crc32(row["states"][0, 9:36].tobytes())
            if key in seen:
                continue
            sample = _sample(row, self.key)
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
    actor = getattr(actor, "actor", actor)
    lines = {}
    for key, attr in MODELS.items():
        model = getattr(actor, attr, None)
        if not isinstance(model, OutletAim) or int(model.examples) < 24:
            continue
        family, task = OBJECTIVES[key]
        if np.any(states[:, family]*states[:, task]):
            _prepare(model, states, lines, family, task)
    if not lines:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in lines:
                continue
            line = lines[i]
            family, task = OBJECTIVES[line.skill]
            if (tick >= HOLD or x[8] or x[36] or not (x[family] and x[task])
                    or (tick <= line.launch and not x[35])):
                del lines[i]
                continue
            cmd = line.command(tick)
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1., 1., 1., cmd.jump, cmd.boost, 0.)
    return apply


def _profiles(timings, steering, frame):
    arrival = round(15*approach(frame)[1])
    cuts = [(n, u, turn, arrival+1-timing if timing else HOLD)
            for (n, u, timing), turn in zip(timings, steering, strict=True)
            if not timing or frame.velocity[2] > 235.]
    yield from cuts
    # A continuous steering correction cannot move a jump or change
    # of steering by half a decision. Try nearby ticks when a faster
    # shot falls between the timings seen during practice.
    seen = {(n, u, jump) for n, u, _, jump in cuts}
    for shift in (-1, 1, -2, 2):
        for n, u, turn, jump in cuts:
            if n < HOLD and (n+shift, u, jump) not in seen:
                seen.add((n+shift, u, jump))
                yield n+shift, u, turn, jump
            if jump < HOLD and (n, u, jump+shift) not in seen:
                seen.add((n, u, jump+shift))
                yield n, u, turn, jump+shift


def _prepare(model, states, lines, family, task):
    counts = model.moments[:, 0, 0].cpu().numpy()
    modes = np.flatnonzero(counts)
    modes = modes[np.argsort(-counts[modes])]
    timings = [(int(i)%TURN_MODES//2, float(model.exits[i])/counts[i], int(i)//TURN_MODES) for i in modes]
    weights = model.weights.cpu().numpy()[modes]
    for i, x in enumerate(states):
        if not (x[family] and x[task] and x[35]) or x[8] or x[36]:
            continue
        frame = _pose(x)
        if frame.velocity[1] >= -600. or frame.ball[1]-frame.me.pos[1] <= 140.:
            continue
        side, features = _design(frame)
        profiles = _profiles(timings, weights @ features, frame)
        line = aim(frame, side, profiles, model.key)
        if line:
            lines[i] = line
