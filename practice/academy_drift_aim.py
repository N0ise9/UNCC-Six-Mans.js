"""Learn the skid and countersteer as separate phases of a two-wheel drift."""
from math import atan2, cos, degrees, hypot, sin

import numpy as np

from academy_finishing import _inputs, _reset
from academy_pinch_aim import _frame
from academy_trick_aim import TrickAim, _plans
from arena import Controls


KEY = "two_wheel_drift"


class DriftAim(TrickAim):
    keys = (KEY,)
    label = "drift"

    @staticmethod
    def features(frame):
        me = frame.me
        lean = 1 if me.roll > 0 else -1
        vx, vy, vz = me.vel
        c, s = cos(me.yaw), sin(me.yaw)
        return [abs(me.roll)*10., (vx*c + vy*s)/100., lean*(vy*c - vx*s)/100.,
                me.pos[2]/4., vz/10.]

    def fit(self, key, demos, skill, stage):
        def samples():
            for row in demos:
                x, y = row["states"][0], row["actions"]
                if x[35] or np.any(y[:, 2] != 1.) or np.any(y[:, 5:]):
                    continue
                lean = 1 if _frame(x).me.roll > 0 else -1
                # Preserve the first genuine countersteer. Averaging the
                # two phases can unload the tires before the slide is held.
                steer = lean*(y[:, 1]-1.)
                change = np.flatnonzero(steer > .1)
                if not len(change) or change[0] < 1:
                    continue
                pivot = int(change[0])
                if np.any(steer[:pivot] >= -.1) or np.any(steer[pivot:] <= .1):
                    continue
                controls = (y[:, [0, 1, 3, 4]]-1.) * [1., lean, lean, lean]
                if (np.any(controls[:pivot] != controls[0])
                        or np.any(controls[pivot:] != controls[pivot])):
                    continue
                yield dict(row, drift=(pivot, *controls[0], *controls[pivot]))
        super().fit(key, samples(), skill, stage)


def _profiles(key, frame, bank):
    distance = np.sum((bank[:, :5] - DriftAim.features(frame))**2, axis=1)
    seen = set()
    for i in np.argsort(distance):
        params = tuple(bank[i, 5:14])
        if params not in seen:
            seen.add(params)
            yield params


def _exit(frame, controls, pivot):
    arena, car = _reset(frame)
    state = car.get_state()
    state.is_on_ground = False
    state.wheels_with_contact = (False,) * 4
    state.has_jumped = state.has_double_jumped = True
    car.set_state(state)
    for tick, command in enumerate(controls):
        if tick == 0 or tick == pivot:
            car.set_controls(_inputs(command))
        arena.step(8)
        state = car.get_state()
        if tick < pivot or not all(state.wheels_with_contact):
            continue
        angle = state.rot_mat.as_angle()
        vx, vy = state.vel.x, state.vel.y
        slip = vx*sin(angle.yaw) - vy*cos(angle.yaw)
        if abs(angle.roll) < .15 and abs(slip) < 180. and hypot(vx, vy) > 730.:
            return abs(degrees(atan2(slip, vx*cos(angle.yaw) + vy*sin(angle.yaw))))
    return float("inf")


def _recover(key, frame, profiles):
    lean = 1 if frame.me.roll > 0 else -1

    def command(values, delta=0.):
        pedal, steer, yaw, roll = values
        steer = float(np.float32(1. + lean*(steer+delta)))-1.
        return Controls(throttle=pedal, steer=steer, yaw=lean*yaw, roll=lean*roll)

    best = float("inf")
    choice = []
    for profile in profiles:
        pivot = int(profile[0])
        slide = [command(profile[1:5])] * pivot
        # The same countersteer can leave too much sideslip on a
        # steeper bank. Keep the learned timing and adjust only steering.
        for delta in (0., -.0125, .0125, -.02, .025, .05, .1):
            if not .1 < profile[6]+delta <= 1.:
                continue
            controls = slide + [command(profile[5:], delta)] * 18
            miss = _exit(frame, controls, pivot)
            if not choice or miss < best:
                best, choice = miss, controls
                if best < 1.6:
                    return choice
    return choice


def plan_drift(actor, states):
    model = getattr(getattr(actor, "actor", actor), "drift_aim", None)
    return _plans(model, states, _recover, _profiles)
