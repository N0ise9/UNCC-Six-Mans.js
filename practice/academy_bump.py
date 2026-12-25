"""Predict the aerial touch and the subsequent goalkeeper intercept together."""
from dataclasses import replace
from math import atan2, degrees, hypot

import numpy as np

from academy_finishing import _inputs, _reset
from arena import Controls
from neural_trials import _car


def _line(frame, keeper, side, turn, start, hold, pitch, yaw):
    from neural_tactics import _on_target

    arena, car = _reset(frame)
    rival = arena.add_car(keeper.team)
    rival.set_state(_car(*keeper.pos, keeper.yaw, hypot(*keeper.vel[:2]), keeper.boost))
    turn = float(np.float32(1.-side*turn))-1.
    d = frame.me.direction
    path = []
    current, ball = car.get_state(), arena.ball.get_state()
    shot = False
    for tick in range(26):
        cmd = Controls(1., steer=turn if tick < start else 0.,
                       jump=start <= tick < start+hold, boost=tick < 16,
                       pitch=pitch if tick == start+1 else 0., yaw=-side*yaw if tick == 6 else 0.)
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        previous, incoming = current, ball
        arena.step(8)
        current, ball = car.get_state(), arena.ball.get_state()
        goal = rival.get_state()
        if not shot and current.ball_hit_info.is_valid:
            shot = (current.pos.z > 150. and not current.is_on_ground
                    and (ball.vel.y-incoming.vel.y)*d > 350.
                    and _on_target(replace(frame, ball=ball.pos.as_tuple(), velocity=ball.vel.as_tuple()), d))
        impact = goal.is_demoed or goal.vel.y*d > 250.
        if not impact and d*(keeper.pos[1]-current.pos.y) >= 100.:
            continue
        # Measure the approach before the collision changes either velocity.
        dx, dy = keeper.pos[0]-previous.pos.x, keeper.pos[1]-previous.pos.y
        vx, vy = previous.vel.x, previous.vel.y
        error = side*degrees(atan2(dx*vy-dy*vx, dx*vx+dy*vy))
        if (not shot or not impact or abs(error) >= 1.9 or goal.ball_hit_info.is_valid
                or (not goal.is_demoed and hypot(*goal.vel.as_tuple()) <= 300.)
                or previous.is_on_ground or previous.pos.z <= 55.
                or abs(incoming.pos.x-keeper.pos[0]) >= 275. or d*(keeper.pos[1]-incoming.pos.y) <= 0.
                or not _on_target(replace(frame, ball=incoming.pos.as_tuple(),
                                          velocity=incoming.vel.as_tuple()), d)):
            return error, None
        # Stop thrust after the bump. The actual drill still plays through
        # with the rival and every other car live until a goal or timeout.
        car.set_controls(_inputs(Controls()))
        before = arena.blue_score if d > 0 else arena.orange_score
        arena.step(192)
        after = arena.blue_score if d > 0 else arena.orange_score
        return error, path+[Controls()]*24 if after > before else None
    return None, None


def intercept(frame, variant):
    keeper = next((c for c in frame.others if c.team != frame.me.team), None)
    if keeper is None or keeper.demolished or hypot(*keeper.vel) > 1.:
        return None
    side = frame.me.direction*(1 if frame.ball[0] > frame.me.pos[0] else -1)
    # On a wide approach, point into the glancing strike first, then
    # counter-yaw in flight to keep the car on the keeper's line.
    profiles = ((2, 3, -1., -1.), (2, 3, -1., 0.), (2, 3, -1., -.6),
                (3, 3, -1., -1.), (3, 2, 0., -1.), (3, 2, 0., 0.),
                (2, 3, -.9, -1.), (2, 3, -.8, -.6), (3, 3, -.85, -1.))
    for profile in profiles[variant:]+profiles[:variant]:
        lo, hi = -.12, .30
        for _ in range(9):
            turn = (lo+hi)*.5
            error, path = _line(frame, keeper, side, turn, *profile)
            if path:
                return path
            if error is None:
                break
            if error > 0.:
                lo = turn
            else:
                hi = turn
    return None
