"""Retarget verified aerial approaches to a new attacking backboard return."""
from math import pi
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_board import _preview, crossing
from academy_feedback import direct_instructor, requirements
from academy_passing import _bank_pose
from neural_features import OBJECTIVES


SKILLS = ("backboard",)
FAMILY, TASK = OBJECTIVES[SKILLS[0]]
CAPACITY = 192


def _start(x):
    if x[FAMILY] and x[TASK] and not (x[8] or x[35] or x[36]) and x[13] > .04:
        frame = _bank_pose(x)
        if frame.ball[1] < 5025. and frame.me.vel[1] > 0.:
            return frame
    return None


def _design(frame):
    approach, wall, heading, elevation = crossing(frame)
    sign = 1 if heading >= pi/2 else -1
    features = [wall, sign*(heading-pi/2), elevation, sign*(approach-pi/2),
                sign*(frame.me.yaw-pi/2), frame.me.pitch, frame.me.vel[1]/1800.,
                frame.velocity[2]/1500.]
    return sign, features


class BoardAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(1, dtype=torch.long))
        self.register_buffer("recent", torch.full((CAPACITY,), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(CAPACITY, 12))

    def fit(self, key, demos, skill, stage):
        if key not in SKILLS:
            return
        count = int(self.examples[0])
        seen = self.recent.cpu().numpy().copy()
        bank = self.profiles.cpu().numpy().copy()
        for row in demos:
            if ("boardAim" not in row or not direct_instructor(row) or not row["success"]
                    or row["error"] > 2. or not all(requirements(skill, stage, row["error"],
                            row["seconds"], row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            frame = _start(x)
            stamp = crc32(x[9:36].tobytes())
            if frame is None or stamp in seen:
                continue
            sign, features = _design(frame)
            _, _, heading, elevation = crossing(frame)
            entry, tilt, delay, dive = row["boardAim"]
            pos = count % CAPACITY
            bank[pos] = (*features, sign*(entry-heading), tilt-elevation, delay, dive)
            seen[pos] = stamp
            count += 1
        self.recent.copy_(torch.from_numpy(seen))
        self.profiles.copy_(torch.from_numpy(bank))
        self.examples.fill_(count)


def _route(frame, bank):
    sign, target = _design(frame)
    approach, wall, heading, elevation = crossing(frame)
    nearest = np.argsort(np.sum((bank[:, :8] - target)**2, axis=1))
    best, choice = float("inf"), None
    # Start with a learned pitch and heading offset. Try alternative learned
    # boost and dive timings only when the forecast misses the return.
    tried, timings = set(), []
    for i in nearest:
        turn, pitch, delay, dive = bank[i, 8:].tolist()
        if (delay, dive) in tried:
            continue
        tried.add((delay, dive))
        timings.append((turn, pitch, delay, dive))
    # Easier starts can all use the same boost and dive timing. A higher
    # return may require powering up later or delaying the nose-down turn.
    turn, pitch, delay, dive = timings[0]
    for wait, shift in ((2, -2), (0, 2), (3, 1), (0, -1), (1, 0), (2, 1),
                        (1, -2), (3, -1), (0, 3), (4, 1), (2, 0), (4, -2)):
        timings.append((turn, pitch, delay + wait, dive + shift/15.))

    def options():
        for i, (turn, pitch, delay, dive) in enumerate(timings):
            for blend in (1., .25, 0.):
                yield heading + blend*sign*turn, elevation + blend*pitch, delay, dive, 0.
            if i == 0 and abs(heading-pi/2) > .10:
                # A straight run after alignment can leave a wide rebound
                # out of reach. Delay boost until the nose points across
                # the field, then vary the cut and dive after the rebound.
                lead = heading + .6*(heading-pi/2)
                for cut in (.35, .55, .80):
                    for wait in (4, 3, 2):
                        for shift in (.30, .20, .10):
                            yield lead, elevation, wait, shift, sign*cut

    for entry, tilt, delay, dive, cut in options():
        for _ in range(14 if cut else 12):
            x, z, path, scored = _preview(frame, approach, wall, entry, tilt, delay, dive, cut=cut)
            if scored and abs(x) < best:
                best, choice = abs(x), path
                if best < .02:
                    return choice
            entry += max(-.25, min(.25, x*(.135 if cut else .23)))
            if not scored:
                tilt += max(-.22, min(.22, z*.14))
    return choice


def plan_boards(actor, states):
    model = getattr(getattr(actor, "actor", actor), "board_aim", None)
    if not isinstance(model, BoardAim) or int(model.examples[0]) < 24:
        return None
    bank = model.profiles[:int(model.examples[0])].cpu().numpy()
    plans = {}
    for i, x in enumerate(states):
        frame = _start(x)
        if frame is not None:
            path = _route(frame, bank)
            if path:
                plans[i] = path
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            if tick >= len(plans[i]) or x[8] or x[36] or not (x[FAMILY] and x[TASK]):
                del plans[i]
                continue
            cmd = plans[i][tick]
            action[:] = (1., 1., 1.+cmd.pitch, 1.+cmd.yaw, 1., 0., cmd.boost, 0.)

    return apply
