"""Transfer wheel alignment and counter-roll from verified single resets."""
from math import cos, sin

import numpy as np

from academy_resets import SinglePlan, _forecast
from academy_trick_aim import TrickAim, _plans


class SingleResetAim(TrickAim):
    keys = ("flip_reset",)
    label = "singleReset"

    def fit(self, demos, skill, stage):
        # Even early in practice, only keep precise native resets. The
        # shared bank also checks origin, objective, quality and duplicates.
        rows = [r for r in demos if r["error"] <= 2. and r.get("hint") is None
                and not (r["states"][0, 6] or r["states"][0, 35])
                and not np.any(r["actions"][:, 5])]
        super().fit(self.keys[0], rows, skill, stage)

    @staticmethod
    def features(frame):
        m = frame.me
        x, y, z = (p-q for p, q in zip(frame.ball, m.pos))
        vx, vy, vz = (p-q for p, q in zip(frame.velocity, m.vel))
        # Compare the projected axle offset in car coordinates. Raw
        # position alone changes with the pass and the side of the field.
        eta = max(0., (z-112.) / max(1., -vz))
        x, y = x+vx*eta, y+vy*eta
        c, s = cos(m.yaw), sin(m.yaw)
        return (eta/.2, vz/100., (c*x+s*y)/24., (c*y-s*x)/24.,
                m.pitch/.3, m.roll/2., vx/150., vy/100.)


def _profiles(key, frame, bank):
    features = SingleResetAim.features(frame)
    nearest = np.argsort(np.sum((bank[:, :8]-features)**2, axis=1))
    seen = set()
    for i in nearest:
        params = tuple(bank[i, 8:12])
        if params not in seen:
            seen.add(params)
            yield params
    # If the learned entries all miss, try softer versions of their
    # pedal inputs. Even a short reverse pulse can change which wheels
    # meet a crossing pass first, and how much spin the impact adds.
    for i in nearest[:36]:
        pitch, bank_trim, brake, pedal = bank[i, 8:12]
        params = pitch, bank_trim, brake, pedal*.5
        if pedal and params not in seen:
            seen.add(params)
            yield params


def _choose(frame, profiles):
    # Simulate the learned controls on this pass. Never access the
    # instructor's search, and never spend the newly acquired dodge.
    # Aim inside one degree to leave margin for contact variation.
    target = 1.
    best, choice = float("inf"), None
    for params in profiles:
        error = _forecast(frame, SinglePlan(frame, *params), single=True)
        if error < best:
            best, choice = error, params
        if best < target:
            return SinglePlan(frame, *choice)
    if best < 180.:
        for step in (.04, .02, .01, .005):
            for axis in (0, 1):
                for sign in (-1, 1):
                    trial = list(choice)
                    trial[axis] += sign*step
                    error = _forecast(frame, SinglePlan(frame, *trial), single=True)
                    if error < best:
                        best, choice = error, trial
                    if best < target:
                        return SinglePlan(frame, *choice)
    return SinglePlan(frame, *choice)


def _aim(key, frame, profiles):
    path = _choose(frame, profiles)
    # Batched inference rounds the first row after planning. Use the
    # launch pose at sensor precision for both serial and batched roll.
    path[0] = path[0](frame)
    return path


def plan_single_reset(actor, states):
    model = getattr(getattr(actor, "actor", actor), "single_reset_aim", None)
    return _plans(model, states, _aim, _profiles)
