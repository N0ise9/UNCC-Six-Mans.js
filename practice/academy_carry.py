"""Plan a controlled pop or approach, then pursue two separated airborne touches."""
from math import atan2, dist, hypot, remainder, tau

import numpy as np

from academy_finishing import _inputs, _reset
from arena import Controls
from neural_air import _carry_approach


CARRIES = ("ground_air", "air_dribble")


def heading(frame):
    return atan2(frame.me.vel[1], frame.me.vel[0])


def intercept(frame):
    distance = dist(frame.me.pos[:2], frame.ball[:2])-150.
    closing = hypot(*frame.me.vel[:2])-hypot(*frame.velocity[:2])
    return round(15*distance/max(1., closing+80.))


def _axis(value):
    # Use the same float32 command encoding in both arenas.
    return float(np.float32(1.+value))-1.


def _preview(frame, turns, start, pedal, lift, brake, delay, steer):
    arena, car = _reset(frame)
    ground = frame.me.grounded
    if not ground:
        state = car.get_state()
        state.is_on_ground = False
        state.wheels_with_contact = (False,)*4
        state.has_jumped = state.has_double_jumped = True
        car.set_state(state)
    path, offsets = [], []
    count = powered = 0
    separated = False
    last = -1
    d = frame.me.direction
    for tick in range(46):
        k = tick-start
        if ground:
            cmd = Controls(pedal if k < 0 else 1., steer=steer if tick == 0 else 0.,
                           jump=0 <= k < 2, boost=k >= delay,
                           pitch=lift if 0 <= k < 5 else brake if k == 5 else 0.)
        else:
            cmd = Controls(yaw=turns[tick] if tick < len(turns) else 0., boost=k >= 0,
                           pitch=lift if k == 0 else brake if k == 1 else 0.)
        path.append(cmd)
        car.set_controls(_inputs(cmd))
        arena.step(8)
        m, b = car.get_state(), arena.ball.get_state()
        hit = m.ball_hit_info
        diff = tuple(x-y for x,y in zip(b.pos.as_tuple(), m.pos.as_tuple()))
        gap = hypot(*diff)
        if hit.is_valid and hit.tick_count_when_hit != last:
            last = hit.tick_count_when_hit
            if not ground or not m.is_on_ground:
                offsets.append(sum(x*y for x,y in zip(diff, m.rot_mat.right.as_tuple())))
            if separated:
                if not count:
                    if ground and (tick not in (start-1, start) or b.vel.z < 200):
                        break
                    first, origin = tick, b.pos.y
                if not ground or count:
                    if (diff[2] < (25 if ground else 35) or d*b.vel.y < 260
                            or dist(m.vel.as_tuple(), b.vel.as_tuple()) > (950 if ground else 800)
                            or (ground and m.pos.z < 135) or (not ground and count and powered < 2)):
                        break
                count += 1
                powered = 0
                if (count >= 3 and (b.pos.z > 350 if ground else tick-first >= 8)
                        and d*(b.pos.y-origin) > (340 if ground else 300)):
                    return 3, offsets, path
            separated = False
        else:
            separated |= gap > 185
            powered += int(cmd.boost and m.boost > 0)
        if ((not ground and (b.pos.z < 200 or m.pos.z < 160 or count and gap > 445))
                or (ground and count and b.pos.z < 94)):
            break
    return min(count, 2), offsets, path


def aim(frame, profiles, gain):
    """Search the observed bank or steering correction and time each chase."""
    ground = frame.me.grounded
    line = heading(frame)
    steer = max(-1., min(1., gain*remainder(line-frame.me.yaw, tau)))
    turns = [] if ground else [_axis(c.yaw) for c in _carry_approach(frame, line)[:8]]
    best, choice = float("inf"), []
    for start, pedal, lift, brake, delay in profiles:
        if start < 1:
            continue
        previous = None
        s = steer
        for _ in range(3 if ground else 1):
            steps, offsets, path = _preview(frame, turns, start, _axis(pedal), _axis(lift),
                                            _axis(brake), delay, _axis(s))
            err = hypot(*offsets)/max(1, len(offsets))**.5
            cost = 500*(3-steps)+err
            if cost < best:
                best, choice = cost, path
                if best < .9:
                    return choice
            if steps < 2 or not offsets or abs(offsets[0]) < .035:
                break
            # Bring the first touch to the center of the hood. Recompute
            # the full chain after each steering change at the launch.
            slope = 25.
            if previous and abs(s-previous[0]) > .0001:
                slope = max(15., min(40., (previous[1]-offsets[0])/(s-previous[0])))
            previous = s, offsets[0]
            s = max(-1., min(1., s+offsets[0]/slope))
        if best < 1.75:
            break
    return choice


def demonstrate(skill, frame, variant):
    if skill == "ground_air":
        turn = intercept(frame)
        profiles = ((turn+offset, pedal, 1., brake, delay)
                    for offset in (0, 1, -1, 2, -2) for delay in (1, 0, 2)
                    for pedal in (.4, 1., .12) for brake in (-1., .6, -.7, 0.))
    else:
        profiles = ((start, 0., pulse, brake, 0) for start in (8, 9, 7, 10, 6, 11)
                    for pulse in (-.25, 0., -.8, -.5, .25, .5, .8) for brake in (-1., 0., -pulse, 1.))
    options = list(profiles)
    first = 7*(variant % 3)
    return aim(frame, options[first:]+options[:first], 7.)
