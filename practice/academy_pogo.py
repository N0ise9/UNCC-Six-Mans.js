"""Plan a powered recovery only after a native nose rebound."""
from itertools import product
from math import atan2, degrees, hypot

import numpy as np

from academy_finishing import _inputs, _reset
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
            burn += old.boost - state.boost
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
