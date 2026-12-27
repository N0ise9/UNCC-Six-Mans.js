"""Plan a powered recovery only after a native nose rebound."""
from itertools import product
from math import atan2, cos, degrees, hypot

import numpy as np

from academy_finishing import _inputs, _reset
from academy_trick_aim import TrickAim, _plans
from academy_pinch_aim import _frame
from arena import Controls


def _flight(frame, entry, delay, yaw):
    arena, car = _reset(frame)
    # _reset normally initializes a grounded shooter. This launch is
    # airborne with both jumps spent, exactly as in the actual lesson.
    state = car.get_state()
    state.is_on_ground = False
    state.wheels_with_contact = (False,) * 4
    state.has_jumped = state.has_double_jumped = True
    car.set_state(state)
    turn = burn = 0.
    impact = None
    previous = frame.me.pitch
    commands = []
    # Match the instructor's float32 stick encoding in the forecast.
    yaw = float(np.float32(1. + yaw)) - 1.
    for tick in range(27):
        if impact is None:
            action = entry[tick] if tick < len(entry) else Controls()
        else:
            action = Controls(pitch=-1, yaw=yaw, boost=tick >= impact + delay)
        commands.append(action)
        car.set_controls(_inputs(action))
        arena.step(8)
        old, state = state, car.get_state()
        if state.is_on_ground or any(state.wheels_with_contact):
            break
        angle = state.rot_mat.as_angle()
        if impact is None:
            if state.vel.z < -650:
                if action.pitch:
                    turn += abs(angle.pitch - previous)
            elif (turn > .1 and state.vel.z > 180 and abs(previous) > .7
                  and min(old.pos.z, state.pos.z) < 125):
                impact = tick
            else:
                break
        elif action.boost and angle.pitch > .2:
            # Crossing a pad must not undo previously observed boost use.
            # Grade drift on the same first controlled rise as the full drill.
            burn += max(0., old.boost - state.boost)
        if burn > 3 and state.pos.z > 190 and state.vel.z > 0 and abs(angle.roll) < .9:
            return degrees(atan2(state.vel.x, hypot(state.vel.y, state.vel.z))), commands
        previous = angle.pitch
    return None, commands


def plan(frame, variant=0):
    """Check opposing rotation pulses, then trim sideways drift on exit."""
    sign = 1 if frame.me.roll > 0 else -1
    delay = (2, 3, 1)[variant % 3]
    # Shorter rolls need fewer ticks to check the spin before impact.
    durations = (2, 3) if frame.me.pos[2] < 820 else (3, 2)
    pitches = ((-1., -.5, 1.), (-.75, .5, -1.), (-1., .75, -.5))[variant % 3]
    best, choice = float("inf"), None
    for pitch, bank, turn, n in product(pitches, (0., -.5, .5), (0., -.5, .5), durations):
        entry = [Controls(pitch=pitch*a, roll=sign*bank*a, yaw=sign*turn*a)
                 for a in (1, -1) for _ in range(n)]
        error, commands = _flight(frame, entry, delay, 0.)
        if error is None:
            continue
        if abs(error) < best:
            best, choice = abs(error), commands
        if best < 1.:
            break
        if abs(error) > 17:
            continue
        # Probe each side of the original line, then interpolate across
        # a sign change. Only keep another fully simulated recovery.
        for yaw in (-.5, .5, -1., 1.):
            drift, commands = _flight(frame, entry, delay, yaw)
            if drift is None:
                continue
            if abs(drift) < best:
                best, choice = abs(drift), commands
            if best < 1.:
                return choice
            if error*drift < 0 and abs(drift) < 35:
                trim = yaw*error/(error-drift)
                residual, commands = _flight(frame, entry, delay, trim)
                if residual is not None and abs(residual) < best:
                    best, choice = abs(residual), commands
                    if best < 1.:
                        return choice
    if choice is not None:
        return choice
    # If no forecast qualifies, let the original controller try this
    # start. The full lesson must still verify every movement.
    from neural_freestyle import demonstration
    return demonstration("pogo", frame, None, variant=variant)


class PogoAim(TrickAim):
    """Learn matched pitch, yaw and counter-roll pulses from controlled rebounds."""
    keys = ("pogo",)
    label = "rebound"

    @staticmethod
    def features(frame):
        car = frame.me
        side = 1 if car.roll > 0 else -1
        return car.pos[2]/115., car.pitch/.26, abs(car.roll)/.32, side*cos(car.yaw)/.2

    def fit(self, key, demos, skill, stage):
        # Derive boost delay from the observed rebound, so a different
        # drop height cannot start the boost before floor contact.
        def samples():
            for row in demos:
                x, y = row["states"], row["actions"]
                rise = np.flatnonzero(x[:, 24] > 0)
                fuel = np.flatnonzero(y[:, 6])
                reverse = np.flatnonzero((y[:, 2]-1.)*(y[0, 2]-1.) < 0)
                if not len(rise) or not len(fuel) or not len(reverse):
                    continue
                start, n = int(rise[0]), int(reverse[0])
                if n not in (2, 3) or fuel[0] < start or np.any(y[:, 5]):
                    continue
                side = 1 if _frame(x[0]).me.roll > 0 else -1
                pitch, yaw, bank = y[0, 2:5]-1.
                params = pitch, side*bank, side*yaw, n, int(fuel[0])-start+1, side*(y[start, 3]-1.)
                yield dict(row, rebound=params)
        super().fit(key, samples(), skill, stage)


def _profiles(key, frame, bank):
    order = np.argsort(np.sum((bank[:, :4]-PogoAim.features(frame))**2, axis=1))
    seen = set()
    for i in order:
        pitch, roll, yaw, ticks, delay, trim = bank[i, 4:10]
        entry = float(pitch), float(roll), float(yaw), int(ticks), int(delay)
        if entry not in seen:
            seen.add(entry)
            yield *entry, float(trim)
    for pitch, roll, yaw, ticks, delay in sorted(seen):
        yield pitch, roll, yaw, 5-ticks, delay, 0.
    # Extra or fewer ticks of rotation, or a fractional nose-down input,
    # can bring a grazing contact back inside the lateral tolerance.
    for pitch, roll, yaw, ticks, delay in sorted(seen)[:36]:
        for adjust in (.125, -.125, .25, -.25):
            if abs(pitch+adjust) <= 1. and pitch+adjust:
                yield pitch+adjust, roll, yaw, ticks, delay, 0.
            if abs(roll+adjust) <= 1.:
                yield pitch, roll+adjust, yaw, ticks, delay, 0.
            if abs(yaw+adjust) <= 1.:
                yield pitch, roll, yaw+adjust, ticks, delay, 0.


def _recover(key, frame, profiles):
    sign = 1 if frame.me.roll > 0 else -1
    best, choice = float("inf"), []
    for pitch, bank, turn, n, delay, trim in profiles:
        entry = [Controls(pitch=pitch*a, roll=sign*bank*a, yaw=sign*turn*a)
                 for a in (1, -1) for _ in range(n)]
        negative = positive = None
        for yaw in dict.fromkeys((sign*trim, 0., -.5, .5, -1., 1.)):
            error, controls = _flight(frame, entry, delay, yaw)
            if error is None:
                continue
            if abs(error) < best:
                best, choice = abs(error), controls
                if best <= 1.4:
                    return choice
            if error < 0:
                negative = yaw, error
            else:
                positive = yaw, error
            if negative and positive:
                a, u = negative
                b, v = positive
                guess = a+(b-a)*u/(u-v)
                residual, controls = _flight(frame, entry, delay, guess)
                if residual is not None and abs(residual) < best:
                    best, choice = abs(residual), controls
                    if best <= 1.4:
                        return choice
    return choice


def plan_pogo(actor, states):
    model = getattr(getattr(actor, "actor", actor), "pogo_aim", None)
    return _plans(model, states, _recover, _profiles)
