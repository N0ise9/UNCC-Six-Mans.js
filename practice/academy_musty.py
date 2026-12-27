"""Read the surface departure, time the backflip and steer the resulting shot."""
from math import atan2, degrees, hypot

import numpy as np

from academy_finishing import _inputs, _reset
from arena import Controls


MUSTYS = ("musty_wall", "musty_ceiling")


def approach(wall, level, side, u):
    """Build moving passes that intersect a backflip after the nose turns down."""
    speed = u(1630 - 170*level, 1740 + 85*level)
    vy, vz = u(180 - 70*level, 275 + 80*level), u(-110, 110)*level
    y = u(-1700, 1100)
    if wall:
        # The wall jump and a sideways dodge move the car infield. Account
        # for the incoming ball's motion over the same flight.
        t = .80
        vx = -side*u(35, 95 + 50*level)
        cx = side*4079
        x = cx - side*u(366 - 24*level, 399 + 17*level) - vx*t
        z = u(885, 1460)
        cz = z - u(78 - 25*level, 112 + 21*level) + vz*t
        gap = t*(speed-vy) + u(196 - 12*level, 228 + 12*level)
    else:
        t = .70
        vx = u(-90, 90)*level
        x = u(-550 - 560*level, 550 + 560*level)
        cx = x + vx*t + side*u(6, 27 + 22*level)
        z, cz = 2031 - u(228 - 19*level, 273 + 21*level) - vz*t, 2031
        gap = t*(speed-vy) + u(155 - 12*level, 194 + 15*level)
    return x, y, z, vx, vy, vz, cx, y-gap, cz, speed


def _move(wall, turn, params, i):
    dodge, burn, hold, trim = params[:4]
    yaw = (turn if wall else trim) if i < dodge else 0.
    if i == dodge and len(params) > 4:
        # Store wall adjustments relative to the infield turn so the
        # same evidence works on both surfaces.
        yaw = params[4]*turn if wall else params[4]
    return Controls(jump=i < hold or i == dodge, boost=i < burn,
                    yaw=yaw,
                    pitch=1. if i == dodge else (trim if wall else 1.) if i < dodge else 0.)


def _preview(frame, wall, turn, params):
    arena, car = _reset(frame)
    dodge = int(params[0])
    old = car.get_state()
    for i in range(dodge+9):
        if i in (0, params[1], params[2], dodge, dodge+1):
            car.set_controls(_inputs(_move(wall, turn, params, i)))
        # A descending ball can already have considerable speed. Match
        # the actual drill's speed gain on the decision with contact.
        if i >= dodge:
            incoming = arena.ball.get_state().vel.as_tuple()
        arena.step(8)
        state = car.get_state()
        if i == dodge and (not state.has_flipped or state.flip_rel_torque.y >= -.6
                           or old.rot_mat.forward.z >= -.62 or old.rot_mat.up.z >= .12):
            break
        if state.ball_hit_info.is_valid:
            b = arena.ball.get_state()
            forward = b.vel.y * frame.me.direction
            if (i < dodge or forward <= 900. or b.vel.z <= 15.
                    or hypot(*b.vel.as_tuple()) <= hypot(*incoming) + 380.):
                break
            return degrees(atan2(b.vel.x, forward) - atan2(-b.pos.x, 5120. - frame.me.direction*b.pos.y))
        old = state
    return None


class Shot(list):
    def __init__(self, wall, turn, params):
        self.params = params
        super().__init__(_move(wall, turn, params, i) for i in range(int(params[0])+9))


def _timings(wall, profiles):
    # Keep the practiced launch first. A faster cross can require an
    # extra tick of boost or an earlier release from the wall, even if
    # that timing never occurred in the nearest successful examples.
    known = {}
    for profile in profiles:
        dodge, burn, hold, trim = profile[:4]
        known[dodge, burn, hold] = trim
        yield dodge, burn, hold, trim, profile[4] if len(profile) > 4 else 0.
    seen = set(known)
    if not wall:
        # A longer ceiling jump drives the car down. Pair it with less
        # boost so it strikes under the dropping pass rather than grazing it.
        for (dodge, burn, hold), trim in known.items():
            for jump in (hold, hold+1, hold-1):
                for fuel in (burn-2, burn-1, burn+1):
                    timing = dodge, fuel, jump
                    if timing not in seen and 0 < fuel <= dodge+1 and 0 < jump < dodge:
                        seen.add(timing)
                        yield *timing, trim, 0.
        # A high cross near the outside edge can require a lateral
        # impulse at impact. Keep full backward pitch and require the
        # native nose-down flip and torque checks on every candidate.
        for yaw in (.35, -.35, .15, -.15):
            for dodge, burn, hold in sorted(seen, reverse=True):
                if hold in (2, 3) and burn >= dodge-1:
                    yield dodge, burn, hold, -yaw*.18, float(np.float32(1.+yaw))-1.
        return
    for dt, fuel, jump in ((0, 1, 0), (0, -1, 0), (0, 2, 0), (0, -2, 0),
                           (0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0)):
        for (dodge, burn, hold), trim in known.items():
            timing = dodge+dt, burn+fuel, hold+jump
            if timing not in seen and 0 < timing[1] <= timing[0] and 0 < timing[2] < timing[0]:
                seen.add(timing)
                yield *timing, trim, 0.


def aim(key, frame, profiles):
    wall = key == "musty_wall"
    turn = frame.me.direction * (1 if frame.me.pos[0] > 0 else -1)
    best, choice = float("inf"), None
    for dodge, burn, hold, initial, yaw in _timings(wall, profiles):
        # Roll on the surface changes which local axis moves the nose
        # across the goal. Sweep a small interval then refine each hit.
        for offset in (0., -.04, .04, -.08, .08, -.12, .12, -.16, .16):
            trim = initial + offset
            for _ in range(4):
                if abs(trim) > .28:
                    break
                trim = float(np.float32(1.+trim))-1.
                params = (dodge, burn, hold, trim, yaw)
                if choice is None:
                    choice = params
                error = _preview(frame, wall, turn, params)
                if error is None:
                    break
                if abs(error) < best:
                    best, choice = abs(error), params
                    if best < .85:
                        return Shot(wall, turn, choice)
                trim -= error / (-220.*turn if wall else 470.)
        if best < 1.6:
            break
    # Simultaneous bumper and wheel contacts can shift by one physics
    # tick. Check nearby stick positions around the best glancing hit.
    if best < 12.:
        dodge, burn, hold, trim, yaw = choice
        for step in range(1, 18):
            for sign in (-1, 1):
                axis = float(np.float32(1.+trim+sign*step*.0015))-1.
                params = dodge, burn, hold, axis, yaw
                error = _preview(frame, wall, turn, params)
                if error is not None and abs(error) < best:
                    best, choice = abs(error), params
                    if best < 1.25:
                        return Shot(wall, turn, choice)
    if wall and 2. < best < 12.:
        # If a glancing wall strike still misses, adjust the impulse
        # without changing where the car left the wall or its backflip.
        dodge, burn, hold, trim, _ = choice
        for yaw in (.15, -.15, .35, -.35):
            for offset in (0., -.04, .04, -.08, .08):
                axis = float(np.float32(1.+trim+offset))-1.
                bias = (float(np.float32(1.+yaw*turn))-1.)*turn
                params = dodge, burn, hold, axis, bias
                error = _preview(frame, wall, turn, params)
                if error is not None and abs(error) < best:
                    best, choice = abs(error), params
                    if best < 1.25:
                        return Shot(wall, turn, choice)
    return Shot(wall, turn, choice)


def demonstrate(key, frame, variant):
    if key == "musty_wall":
        timings = [(9, 6, 1), (9, 7, 1), (10, 4, 2), (10, 5, 2), (9, 5, 1), (10, 6, 1)]
    else:
        timings = [(8, 9, 2), (8, 9, 3), (8, 7, 2), (8, 6, 2), (9, 8, 2), (9, 9, 3)]
    i = variant % 3
    return aim(key, frame, [(*t, 0.) for t in timings[i:]+timings[:i]])
