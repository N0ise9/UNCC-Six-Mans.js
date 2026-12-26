"""Learn and refine how to meet a cross in the air from qualified practice."""
from math import cos
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_pinch_aim import _frame
from neural_features import OBJECTIVES
from neural_specials import preview_cross


FAMILY, TASK = OBJECTIVES["redirect"]
CAPACITY = 256


def _start(x):
    if not (x[FAMILY] and x[TASK] and x[6]) or x[8] or x[35] or x[36]:
        return None
    frame = _frame(x)
    if (abs(frame.velocity[0]) >= 650. and frame.velocity[0]*frame.ball[0] < 0
            and frame.ball[0]*cos(frame.me.yaw) > 0):
        return frame


def _features(frame):
    # Reflect the incoming pass so either flank teaches both directions.
    m = frame.me
    side = 1 if frame.ball[0] > 0 else -1
    vx, vy, vz = frame.velocity
    t = max(0., side*(frame.ball[0]-m.pos[0])/abs(vx))
    return (side*cos(m.yaw)*4., t*5., side*m.pos[0]/140., abs(vx)/350.,
            (frame.ball[1]-m.pos[1]-t*(m.vel[1]-vy))/130.,
            (frame.ball[2]-m.pos[2]+(vz-m.vel[2])*t)/70., frame.ball[2]/300.)


class RedirectAim(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros((), dtype=torch.long))
        self.register_buffer("recent", torch.full((CAPACITY,), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(CAPACITY, 10, dtype=torch.float64))

    def fit(self, demos, skill, stage):
        count = int(self.examples)
        profiles = self.profiles.cpu().numpy().copy()
        seen = self.recent.cpu().numpy().copy()
        for row in demos:
            if ("redirectAim" not in row or not direct_instructor(row) or not row["success"]
                    or row["error"] > 2. or not all(requirements(skill, stage, row["error"],
                                        row["seconds"], row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            frame = _start(x)
            stamp = crc32(x[9:36].tobytes())
            if frame is None or stamp in seen:
                continue
            sample = (*_features(frame), *row["redirectAim"])
            if not np.isfinite(sample).all():
                raise ValueError("Non-finite redirect controls")
            seen[count % CAPACITY] = stamp
            profiles[count % CAPACITY] = sample
            count += 1
        self.recent.copy_(torch.from_numpy(seen))
        self.profiles.copy_(torch.from_numpy(profiles))
        self.examples.fill_(count)


def _forecast(frame, profiles):
    side = 1 if frame.ball[0] > 0 else -1
    nearest = np.argsort(np.sum((profiles[:, :7]-_features(frame))**2, axis=1))
    observed = dict.fromkeys(map(tuple, profiles[nearest, 7:].tolist()))
    # Recombine observed yaw corrections with other successful launch profiles.
    # Keep jump timing paired with pitch so a late jump cannot erase the lift.
    lifts = dict.fromkeys((pitch, delay) for pitch, _, delay in observed)
    angles = dict.fromkeys(trim for _, trim, _ in observed)
    candidates = observed.copy()
    for pitch, delay in lifts:
        for trim in angles:
            candidates[pitch, trim, delay] = None
    # Wider or faster passes can need a turn outside the learned range.
    for pitch, delay in lifts:
        for delta in (.04, .08, .12, .16):
            for trim in (min(angles)-delta, max(angles)+delta):
                if abs(trim) <= .2:
                    candidates[pitch, trim, delay] = None
    # Contact can move by a whole decision at a different approach speed.
    # Try a neighboring jump time on the observed turns and lift angles.
    for pitch, trim, delay in list(candidates):
        if delay:
            candidates[pitch, trim, delay-1] = None
        candidates[pitch, trim, delay+1] = None
    best, choice = float("inf"), None
    errors = {}
    for pitch, trim, delay in list(candidates)[:192]:
        samples = errors.setdefault((pitch, delay), {})
        for _ in range(4):
            if trim in samples:
                break
            path, miss, scored = preview_cross(frame, side, pitch, trim, delay)
            if miss is None:
                break
            if scored and abs(miss) < best:
                best, choice = abs(miss), path
                if best < .025:
                    return choice
            opposite = [(x, y) for x, y in samples.items() if y*miss < 0.]
            samples[trim] = miss
            if not opposite:
                break
            # Refine between near passes, testing each new turn in physics.
            x, y = min(opposite, key=lambda pair: abs(trim-pair[0]))
            trim += (x-trim)*max(.12, min(.88, miss/(miss-y)))
    # A thin contact can change the impact frame without bracketing zero.
    # Check smaller corrections around the best scoring flight in both axes.
    if choice and best > .03:
        pitch, trim, delay = choice.aim
        for delta in (-.01, .01, .02, -.02, .04, -.04):
            for tilt, turn in ((pitch+delta, trim), (pitch, trim+delta)):
                path, miss, scored = preview_cross(frame, side, tilt, turn, delay)
                if scored and abs(miss) < best:
                    best, choice = abs(miss), path
                    if best < .025:
                        return choice
    return choice


def plan_redirects(actor, states):
    model = getattr(getattr(actor, "actor", actor), "redirect_aim", None)
    if not isinstance(model, RedirectAim) or int(model.examples) < 24:
        return None
    bank = model.profiles[:int(model.examples)].cpu().numpy()
    paths = {}
    for i, x in enumerate(states):
        frame = _start(x)
        if frame is not None:
            path = _forecast(frame, bank)
            if path:
                paths[i] = path
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in paths:
                continue
            if tick >= len(paths[i]) or x[8] or x[35] or x[36] or not (x[FAMILY] and x[TASK]):
                del paths[i]
                continue
            cmd = paths[i][tick]
            action[:] = (1.+cmd.throttle, 1., 1.+cmd.pitch, 1.+cmd.yaw, 1., cmd.jump, cmd.boost, 0.)
    return apply
