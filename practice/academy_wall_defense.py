"""Plan a wall launch and a near-wing clearance from the visible shot."""
from math import atan2, degrees

import numpy as np

from academy_finishing import _inputs, _reset
from arena import Controls


def _profiles(board, crossing):
    # Jump, boost duration, steering duration, second jump after takeoff,
    # yaw against the turn, pitch. A keeper starting outside the shot must
    # cross its path to clear to the near wing instead of across the goal.
    if board:
        return [(4, 8, 6, 0, 0, 0), (5, 8, 6, 0, 0, 0), (4, 4, 6, 0, 0, 0),
                (5, 4, 2, 0, 0, 0), (4, 8, 2, 0, 0, 0), (4, 4, 2, 0, 0, 0),
                (5, 8, 6, 0, -1, 0), (5, 4, 6, 0, 1, 0), (4, 8, 6, 0, -1, 0)]
    if crossing:
        return [(3, 10, 4, 3, -1, -.51), (3, 10, 4, 3, -1, 0), (3, 10, 4, 0, 0, 0),
                (3, 10, 4, 2, -1, .5), (2, 3, 2, 3, -1, -.5),
                (3, 0, 4, 3, -1, -.51), (2, 0, 4, 3, -1, -.51)]
    return [(3, 0, 4, 0, 0, 0), (2, 0, 4, 0, 0, 0), (3, 10, 4, 0, 0, 0),
            (3, 10, 4, 3, 0, -.5), (2, 0, 4, 2, 0, 0), (3, 0, 2, 0, 0, 0),
            (2, 0, 2, 0, 0, .8)]


def _path(profile, sign, turn):
    launch, boost, switch, dodge, yaw, pitch = profile
    # Match the precision used to transmit each control to the simulator.
    steer = float(np.float32(1 + sign*turn)) - 1
    return [Controls(1., steer if i < switch else 0.,
                     pitch=pitch if i >= launch else 0., yaw=sign*yaw if i >= launch else 0.,
                     jump=(i in (launch, launch+dodge) if dodge else launch <= i < launch+3),
                     boost=i < boost) for i in range(12)]


def _forecast(frame, board, path, toward):
    """Try one path in an isolated field. The actual play still decides."""
    arena, car = _reset(frame)
    d = frame.me.direction
    lined = launched = False
    c, b = car.get_state(), arena.ball.get_state()
    for command in path:
        old, shot = c, b
        car.set_controls(_inputs(command))
        arena.step(8)
        c, b = car.get_state(), arena.ball.get_state()
        if old.is_on_ground:
            if (abs(command.steer) > .2 and abs(c.vel.x) > 80.
                    and c.vel.x*(shot.pos.x-old.pos.x) > 0.):
                lined = True
            if command.jump and not c.is_on_ground:
                if board:
                    launched = lined and d*shot.pos.y < -4490 and c.vel.y*d > 200
                else:
                    launched = lined and d*old.pos.y < -5120 and old.pos.z > 580 and c.vel.z < -190
        if c.ball_hit_info.is_valid:
            # Positive error means the car needs a tighter turn toward
            # the feed. A shot approached from outside needs the opposite
            # starting angle to reach the very same wing.
            target = 45 if shot.pos.x*toward > 0 else -45
            forward = b.vel.y*d
            error = degrees(atan2(b.vel.x*toward, forward)) - target
            valid = launched and forward > (700 if board else 400)
            if board:
                valid &= shot.vel.y*d < 0 and shot.pos.y*d < -4660 and shot.pos.z > 680 and c.pos.z > 520
            return error, valid
        if (board and b.vel.y*d > 0) or b.pos.y*d < -5220:
            break
    return (180. if (b.pos.x-c.pos.x)*toward > 0 else -180.), False


def plan(skill, frame, variant=0):
    if skill not in ("backboard_clear", "squishy_save"):
        raise ValueError("Unknown wall defense lesson")
    board = skill == "backboard_clear"
    offset = frame.ball[0] - frame.me.pos[0]
    toward = 1 if offset > 0 else -1
    sign = toward * frame.me.direction * (-1 if board else 1)
    crossing = toward * frame.ball[0] < 0
    profiles = _profiles(board, crossing)
    first = (2 * variant) % len(profiles)
    best, path = float("inf"), None
    for profile in profiles[first:] + profiles[:first]:
        # Use the projected contact, not the starting lateral offset of
        # a ball moving toward the wing, to seed the steering search.
        distance = toward * (offset + .45*frame.velocity[0])
        gain = (distance + (62 if crossing else -54)) / (253 if board else 214)
        lo, hi = .21, 1.
        # Alternate initial steering for grazing impacts. A different
        # contact tick can put the solution on another branch entirely.
        turn = min(.99, max(.28, gain)) if not variant else (.605 if variant == 1 else .85)
        for _ in range(10):
            proposal = _path(profile, sign, turn)
            error, valid = _forecast(frame, board, proposal, toward)
            if valid and abs(error) < best:
                best, path = abs(error), proposal
                if best < .6:
                    return path
            if error > 0:
                lo = turn
            else:
                hi = turn
            if hi-lo < .0006:
                break
            turn = (lo+hi)/2
        if best < 1.35:
            return path
    return path or _path(profiles[first], sign, .8)
