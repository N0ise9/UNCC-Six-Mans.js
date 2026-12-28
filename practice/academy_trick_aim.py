"""Transfer the timings and continuous inputs of verified wall tricks."""
from dataclasses import replace
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
import academy_musty
import academy_resets
from academy_musty import MUSTYS
from academy_pinch_aim import _frame
from academy_trick import TRICKS, aim
from neural_features import OBJECTIVES


CAPACITY = 160


def _features(f):
    m = f.me
    return [abs(m.pos[0])/180., m.pos[2]/100., abs(m.vel[0])/180., m.vel[1]/140.,
            m.vel[2]/180., f.ball[1]-m.pos[1], abs(f.velocity[0])/110., f.velocity[1]/130.]


class TrickAim(nn.Module):
    keys = TRICKS
    label = "trick"
    features = staticmethod(_features)

    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(self.keys), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(self.keys), CAPACITY), -1, dtype=torch.long))
        self.register_buffer("bank", torch.zeros(len(self.keys), CAPACITY, 18, dtype=torch.float64))

    def fit(self, key, demos, skill, stage):
        i = self.keys.index(key)
        family, task = OBJECTIVES[key]
        count = int(self.examples[i])
        bank = self.bank[i].cpu().numpy().copy()
        seen = self.recent[i].cpu().numpy().copy()
        for row in demos:
            if (self.label not in row or not direct_instructor(row) or not row["success"]
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            if not (x[family] and x[task]) or x[8] or x[36]:
                continue
            fingerprint = crc32(x[9:36].tobytes())
            if fingerprint in seen:
                continue
            sample = (*self.features(_frame(x)), *row[self.label])
            if not np.isfinite(sample).all():
                raise ValueError("Non-finite trick controls")
            bank[count % CAPACITY, :len(sample)] = sample
            seen[count % CAPACITY] = fingerprint
            count += 1
        self.bank[i].copy_(torch.from_numpy(bank))
        self.recent[i].copy_(torch.from_numpy(seen))
        self.examples[i].fill_(count)


def _candidates(key, frame, bank):
    order = np.argsort(np.sum((bank[:, :8]-_features(frame))**2, axis=1))
    # A turtle launch can include a timed correction on the wall. Earlier
    # banks have zero padding here, which leaves the original inputs intact.
    stop = 18 if key == "lix_jump" else 17
    profiles = [tuple(bank[i, 8:stop]) for i in order[:80]]
    yield from profiles
    for i in order[:20]:
        for amount in (-.08, .08):
            candidate = list(bank[i, 8:stop])
            candidate[4 if key == "lix_jump" else 3] += amount
            yield candidate
    if key == "turtle":
        # A crossing ball can require the opposite lateral correction,
        # even when the car reaches the curve at a familiar speed. Keep
        # the learned pitch release and try mirroring the whole turn,
        # then just the yaw or bank. A quieter approach can also keep
        # the ball centered until the wall adjustment takes effect.
        for switch, pitch, yaw, roll, guide, trim, tick, turn, lean in profiles:
            yield switch, pitch, -yaw, -roll, -guide, -trim, tick, -turn, -lean
            yield switch, pitch, -yaw, roll, -guide, trim, 0, 0., 0.
            yield switch, pitch, yaw, -roll, guide, -trim, 0, 0., 0.
            yield switch, pitch, yaw*.5, roll*.5, guide, trim, 0, 0., 0.
            yield 3760., pitch, yaw*.15, roll*.15, guide, trim, 0, 0., 0.
            yield 3800., pitch, -yaw*.15, -roll*.15, guide, trim, 0, 0., 0.


class MustyAim(TrickAim):
    keys = MUSTYS
    label = "musty"

    @staticmethod
    def features(f):
        m = f.me
        side = 1 if m.pos[0] > 0 else -1
        return [side*(f.ball[0]-m.pos[0])/50., (f.ball[1]-m.pos[1])/80.,
                (f.ball[2]-m.pos[2])/55., m.vel[1]/115., side*f.velocity[0]/75.,
                f.velocity[1]/110., f.velocity[2]/90., abs(m.pos[0])/800.]


class ResetAim(TrickAim):
    keys = ("chain_reset",)
    label = "chain"

    @staticmethod
    def features(f):
        m = f.me
        return [abs(m.roll)*30., m.vel[1]/55., m.vel[2]/30.,
                np.sign(m.roll)*m.vel[0]/65., f.ball[2]-m.pos[2]]


def _stalls(key, frame, bank):
    order = np.argsort(np.sum((bank[:, :5]-ResetAim.features(frame))**2, axis=1))
    seen = set()
    for i in order:
        params = tuple(bank[i, 5:8])
        if params not in seen:
            seen.add(params)
            yield params


def _timings(key, frame, bank):
    target = MustyAim.features(frame)
    order = np.argsort(np.sum((bank[:, :8]-target)**2, axis=1))
    seen = set()
    for i in order:
        # Column 12 was zero padding in earlier banks, corresponding
        # to a straight backflip. Mirror both steering and dodge yaw.
        params = list(bank[i, 8:13])
        if len(params) == 4:
            params.append(0.)
        if key == "musty_ceiling" and np.sign(bank[i, 0]) != np.sign(target[0]):
            params[3] *= -1
            params[4] *= -1
        timing = (*params[:3], params[4])
        if timing in seen:
            continue
        seen.add(timing)
        yield params


def plan_mustys(actor, states):
    model = getattr(getattr(actor, "actor", actor), "musty_aim", None)
    return _plans(model, states, academy_musty.aim, _timings)


def plan_resets(actor, states):
    model = getattr(getattr(actor, "actor", actor), "reset_aim", None)
    return _plans(model, states, lambda key, f, profiles: academy_resets.aim(f, profiles), _stalls)


def plan_tricks(actor, states):
    model = getattr(getattr(actor, "actor", actor), "trick_aim", None)
    return _plans(model, states, aim, _candidates)


def _plans(model, states, forecast, candidates):
    if not isinstance(model, TrickAim):
        return None
    paths = {}
    for i, key in enumerate(model.keys):
        count = int(model.examples[i])
        if count < 24:
            continue
        family, task = OBJECTIVES[key]
        bank = model.bank[i, :count].cpu().numpy()
        for j, x in enumerate(states):
            grounded = key in MUSTYS or key == "lix_jump"
            if not (x[family] and x[task]) or x[36] or x[8] or bool(x[35]) != grounded:
                continue
            f = _frame(x)
            f = replace(f, me=replace(f.me, grounded=bool(x[35])))
            paths[j] = family, task, forecast(key, f, candidates(key, f, bank))
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in paths:
                continue
            family, task, path = paths[i]
            if tick >= len(path) or x[36] or not (x[family] and x[task]):
                del paths[i]
                continue
            cmd = path[tick]
            if callable(cmd):
                cmd = cmd(replace(_frame(x), time=tick/15, flip_available=bool(x[6])))
            action[:] = (1.+cmd.throttle, 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw, 1.+cmd.roll,
                         cmd.jump, cmd.boost, 0.)
    return apply
