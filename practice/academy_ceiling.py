"""Time the retained flip from a ceiling drop against a crossing pass."""
from math import degrees

import numpy as np

from academy_finishing import _error, _inputs, _reset
from arena import Controls


def _path(dodge, trim):
    return [Controls(jump=i == dodge, pitch=-1. if i in (14, dodge) else 0.,
                     yaw=trim if 6 <= i <= 10 else 0.) for i in range(dodge+8)]


def _preview(frame, path):
    field, car = _reset(frame)
    d = frame.me.direction
    for cmd in path:
        car.set_controls(_inputs(cmd))
        field.step(8)
        state = car.get_state()
        if state.ball_hit_info.is_valid:
            ball = field.ball.get_state()
            if not state.has_flipped or ball.vel.y*d < 500:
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


def plan(frame, variant):
    d = frame.me.direction
    offset = d*(frame.ball[1]-frame.me.pos[1])
    release = round(20.5+(offset-1840.)/145.) + (0,-1,1)[variant%3]
    best, path = float("inf"), None
    for delta in (0, 1, -1, 2, -2, 3, -3):
        dodge = release+delta
        for start in (0., -.27, .27):
            trim = start
            for _ in range(6):
                trim = float(np.float32(1.+max(-.65, min(.65, trim))))-1.
                commands = _path(dodge, trim)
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
    return path or _path(release, 0.)
