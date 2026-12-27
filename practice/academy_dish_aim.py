"""Fit backboard launches and strike angles to verified Doomsee finishes."""
from math import radians

import numpy as np

from academy_pinch_aim import _frame
from academy_trick_aim import TrickAim
from arena import Controls
from neural_attacks import _dish_preview
from neural_features import OBJECTIVES


def _crossing(frame):
    # Time to cross the pass at the current relative speed. The actual
    # dodge lead is learned from shots that scored on the full field.
    side = 1 if frame.me.pos[0] > 0 else -1
    closing = side*(frame.velocity[0]-frame.me.vel[0])
    return side*(frame.me.pos[0]-frame.ball[0])/max(100., closing)


class DishAim(TrickAim):
    keys = ("doomsee",)
    label = "dish"

    @staticmethod
    def features(frame):
        return (_crossing(frame)*15, (frame.me.pos[1]-frame.ball[1])/28.,
                (frame.me.pos[2]-frame.ball[2])/30., abs(frame.velocity[0])/50.,
                frame.ball[2]/90.)

    def fit(self, key, demos, skill, stage):
        def samples():
            for row in demos:
                x, y = row["states"], row["actions"]
                jumps = np.flatnonzero(y[:, 5])
                touches = np.flatnonzero(x[:, 8])
                if len(jumps) != 2 or not x[0, 35] or not len(touches) or row["error"] > 2.:
                    continue
                takeoff, dodge = map(int, jumps)
                if not (takeoff + 2 < dodge < touches[0]) or y[dodge, 2] != 0.:
                    continue
                f = _frame(x[0])
                side = 1 if f.me.pos[0] > 0 else -1
                lead = _crossing(f)*15-dodge
                trim = float(y[takeoff+1, 2])-1.
                corner = side*(float(y[dodge, 3])-1.)
                yield dict(row, dish=(takeoff, lead, trim, corner))
        super().fit(key, samples(), skill, stage)


def _profiles(frame, bank):
    features = DishAim.features(frame)
    order = np.argsort(np.sum((bank[:, :5]-features)**2, axis=1))
    seen = set()
    close = []
    for i in order:
        takeoff, lead, pitch, yaw = bank[i, 5:9]
        line = int(takeoff), round(features[0]-lead), float(pitch), float(yaw)
        if line not in seen:
            close.append(line)
            seen.add(line)
            yield line
    # Between familiar feeds, the nose can cross the pass on either
    # side of a decision. Check both neighboring timings.
    for jump, dodge, pitch, yaw in close[:24]:
        for dt in (0, -1, 1):
            for dp in (-.025, .025, -.05, .05):
                line = jump, dodge+dt, pitch+dp, yaw
                if line not in seen:
                    seen.add(line)
                    yield line


def _route(frame, bank):
    side = 1 if frame.me.pos[0] > 0 else -1
    coast = Controls(throttle=1.)
    best, choice = radians(10), None
    for jump, dodge, pitch, yaw in _profiles(frame, bank):
        if not jump+2 < dodge < 28:
            continue
        # The shared physics preview checks a native flip, first impact
        # inside the post, forward speed and a goal with no second touch.
        path = [coast]*(dodge+6)
        path[jump] = Controls(throttle=1., jump=True)
        path[dodge] = Controls(throttle=1., jump=True, pitch=-1., yaw=side*yaw)
        for shift in (0., -.00625, .00625, -.0125, .0125, -.01875, .01875):
            trim = float(np.float32(1.+pitch+shift))-1.
            path[jump+1:dodge-1] = [Controls(throttle=1., pitch=trim)]*(dodge-jump-2)
            error = _dish_preview(frame, path, radians(10) if not shift else best)
            if error is None:
                if not shift:
                    break
                continue
            if error < best:
                best, choice = error, path + [coast]*17
                if best < radians(1.85):
                    return choice
    # A crossing near the edge of the striking corner can need a finer
    # adjustment than the closest transferred pitch. Keep only lines
    # that still score cleanly when the launch angle changes.
    if choice and best > radians(1.85):
        jump, dodge = (i for i, cmd in enumerate(choice) if cmd.jump)
        for scale in (.003125, .0015625, .00078125):
            for sign in (-1, 1):
                path = choice[:dodge+6]
                trim = float(np.float32(1.+path[jump+1].pitch+sign*scale))-1.
                path[jump+1:dodge-1] = [Controls(throttle=1., pitch=trim)]*(dodge-jump-2)
                error = _dish_preview(frame, path, best)
                if error is not None and error < best:
                    best, choice = error, path + [coast]*17
                    if best < radians(1.85):
                        return choice
    return choice


def plan_dish(actor, states):
    model = getattr(getattr(actor, "actor", actor), "dish_aim", None)
    if not isinstance(model, DishAim) or int(model.examples[0]) < 24:
        return None
    bank = model.bank[0, :int(model.examples[0])].cpu().numpy()
    family, task = OBJECTIVES["doomsee"]
    plans = {}
    for i, x in enumerate(states):
        if x[family] and x[task] and x[35] and not x[36] and not x[8] and x[20]*5200. > 5070.:
            path = _route(_frame(x), bank)
            if path:
                plans[i] = path
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            if tick >= len(plans[i]) or x[36] or not (x[family] and x[task]):
                del plans[i]
                continue
            c = plans[i][tick]
            action[:] = (1.+c.throttle, 1., 1.+c.pitch, 1.+c.yaw, 1., c.jump, 0., 0.)
    return apply
