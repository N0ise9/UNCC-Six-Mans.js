"""Time the retained flip from a ceiling drop against a crossing pass."""
from math import degrees

import numpy as np

from academy_finishing import _error, _inputs, _reset
from arena import Controls


def _path(dodge, trim, throttle=0.):
    return [Controls(throttle=throttle if 4 <= i <= dodge else 0., jump=i == dodge,
                     pitch=-1. if i in (14, dodge) else 0.,
                     yaw=trim if 6 <= i <= 10 else 0.) for i in range(dodge+8)]


def _preview(frame, path):
    field, car = _reset(frame)
    d = frame.me.direction
    detached = False
    dodge = None
    for tick, cmd in enumerate(path):
        car.set_controls(_inputs(cmd))
        field.step(8)
        state = car.get_state()
        if not state.is_on_ground and not state.has_jumped and state.has_flip_or_jump():
            detached = True
        if state.has_flipped and dodge is None:
            dodge = tick
        if state.ball_hit_info.is_valid:
            ball = field.ball.get_state()
            if (not detached or dodge is None or tick-dodge > 6 or state.pos.z <= 460
                    or ball.vel.y*d < 500):
                break
            angle = degrees(_error(ball, d))*d
            if abs(angle) < 2.:
                scores = field.blue_score if d == 1 else field.orange_score
                car.set_controls(_inputs(Controls()))
                field.step(320)
                clean = car.get_state().ball_hit_info.tick_count_when_hit == state.ball_hit_info.tick_count_when_hit
                return angle, clean and (field.blue_score if d == 1 else field.orange_score) > scores
            return angle, False
    return None, False


def aim(frame, profiles):
    """Verify the retained dodge and the full resulting shot for each approach."""
    best, path = float("inf"), None
    seen = set()
    for dodge, throttle, initial in profiles:
        throttle = float(np.float32(1.+throttle))-1.
        trim = initial
        for _ in range(7):
            trim = float(np.float32(1.+max(-.65, min(.65, trim))))-1.
            key = dodge, throttle, trim
            if key in seen:
                break
            seen.add(key)
            commands = _path(dodge, trim, throttle)
            angle, clean = _preview(frame, commands)
            if clean:
                return commands
            if angle is None:
                break
            if abs(angle) < best:
                best, path = abs(angle), commands
            if abs(angle) < 2.:
                break
            trim -= angle/85.
    return path


def plan(frame, variant):
    offset = frame.me.direction*(frame.ball[1]-frame.me.pos[1])
    release = round(20.5+(offset-1840.)/145.) + (0, -1, 1)[variant%3]
    # A late dodge pops a descending ball above the crossbar. Control
    # approach speed independently of the trim that aims between the posts.
    timings = dict.fromkeys([20, release, release-1, release+1, release-2,
                              release+2, release-3, release+3])
    profiles = ((dodge, throttle, trim) for throttle in (0., -.2, .2, -.4, .4)
                for dodge in timings for trim in (0., -.27, .27))
    return aim(frame, profiles) or _path(release, 0.)
