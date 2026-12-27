"""Instructor inputs for separated airborne contacts and a board finish."""
from dataclasses import replace
from itertools import product
from math import atan2, dist

import numpy as np
import RocketSim as rs

from academy_entry import _launch
from arena import Controls
from academy_metrics import _goal
from neural_air import _TOUCHES, _airborne_contact, _on_target, _rebounded
from simulation import _observe


def ceiling_return(frame, variant):
    """Time a jump into the descending feed, then chase the Musty hit."""
    d = frame.me.direction
    gap = d * (frame.ball[1] - frame.me.pos[1])
    closing = max(1., d * (frame.me.vel[1] - frame.velocity[1]))
    # A launch includes an early boost and a backward dodge. Together
    # they cover about 120 uu more than coasting to the flip at 0.7 s.
    wait = max(0, min(2, round(15 * ((gap - 120)/closing - .7))))
    approach = [Controls(throttle=1)] * wait
    launch = [Controls(jump=i in (0, 1, 8), pitch=int(i <= 8), boost=i < 6)
              for i in range(11)]
    # The dodge carries the nose up through the return line. Start the
    # burn after the first hit, while the car is pointing upward, then
    # coast so the rebound has room to drop below the car.
    # A longer pulse at the same instant can carry the car past the
    # rebound. On the last retry, let the nose rise one frame further
    # before spending the same two ticks of boost as the short pursuit.
    coast, burn = ((2, 3), (2, 2), (3, 2))[variant % 3]
    def pursue(now):
        return Controls(boost=now.me.pitch > .2 and d*now.velocity[1] > 800)

    return approach + launch + [Controls()] * coast + [pursue] * burn + [Controls()] * 30


def _turn(error):
    """Turn about the car's up axis and brake its spin before contact.

    Model the free-air yaw response over eight 120 Hz ticks per input.
    Fractional input also damps angular velocity. Without that term the
    remaining spin deflects the last of several impacts off the goal line.
    """
    impulse, damping = .0759001, .01597894
    angle = abs(error)
    unit = impulse * 8 / 15
    n = min(4, int((angle / unit)**.5))
    start = stop = (angle / unit - n*n) / (2*n + 1)

    def residual(a, b):
        spin = turn = 0.
        for u in (a, *([1.]*n), *([-1.]*n), -b):
            for _ in range(8):
                spin = spin * (1 - damping*(1 - abs(u))) + impulse*u
                turn += spin / 120
        return turn - angle, spin

    # Two unknowns, desired heading and zero residual spin. Adjust only
    # the first and last inputs around the full-stick turn and brake.
    for _ in range(3):
        t, w = residual(start, stop)
        a, b = residual(start + .001, stop)
        c, d = residual(start, stop + .001)
        a, b, c, d = a-t, b-w, c-t, d-w
        det = a*d - c*b
        if abs(det) < 1e-12:
            break
        start -= .001 * (t*d - w*c) / det
        stop -= .001 * (w*a - t*b) / det
    sign = 1 if error >= 0 else -1
    return [max(-1., min(1., sign*u)) for u in [start] + [1.]*n + [-1.]*n + [-stop]]


def _project(frame, path, required):
    """Predict distinct contacts and a clean finish in an isolated physics field.

    Return the predicted aim error and the number of inputs to the shot.
    The real attempt still has to execute the sequence in the full arena.
    """
    arena, car = _launch(frame)
    d = frame.me.direction
    count = 0
    rebound = separated = False
    previous = frame
    for tick, cmd in enumerate(path):
        car.set_controls(rs.CarControls(yaw=cmd.yaw, pitch=cmd.pitch, boost=cmd.boost))
        arena.step(8)
        state, ball = car.get_state(), arena.ball.get_state()
        if state.pos.z < 160 or ball.pos.z < 200:
            break
        hit = state.ball_hit_info
        touched = hit.is_valid and hit.tick_count_when_hit >= arena.tick_count-8
        gap = dist(state.pos.as_tuple(), ball.pos.as_tuple())
        if state.is_on_ground and not (touched and separated and rebound
                and _airborne_contact(state, _observe(car, state), gap)):
            break
        current = replace(frame, time=frame.time+(tick+1)/15, ball=ball.pos.as_tuple(),
                          velocity=ball.vel.as_tuple())
        if touched:
            if separated:
                if rebound:
                    finish = replace(current, spin=ball.ang_vel.as_tuple())
                    if _on_target(finish):
                        return _goal(finish, previous, rebound=True), tick+1
                    break
                count += 1
                if count >= required or ball.vel.y*d < 350:
                    break
            separated = False
        else:
            if _rebounded(previous, current):
                if count != required-1:
                    break
                rebound = True
            separated |= gap > 185
        previous = current
    return float("inf"), 0


def _analog(value):
    # Match the student's offset, float32 action encoding in the preview.
    return float(np.float32(1.+value))-1.


def chase(name, frame, variant):
    """Infer the chase window from the observed gap, speeds and ball drag."""
    m, d = frame.me, frame.me.direction
    gap = d * (frame.ball[1] - m.pos[1])
    double = name == "double_touch"
    approach = 365 if double else 246
    if gap < approach + 145 or d * (m.vel[1] - frame.velocity[1]) < 200:
        return None
    # Predict the last coast tick before the controlled approach to the
    # first contact. The car keeps its pace while the ball decelerates.
    decay = .97 ** (1/120)
    def miss(ticks):
        travel = decay * (1 - decay**(8*ticks)) / ((1-decay)*120)
        return abs(gap + d*(frame.velocity[1]*travel - m.vel[1]*ticks/15) - approach)

    start = min(range(1, 31), key=miss) + (1 if double else 4)
    rot = rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat()
    yaw = [_analog(v) for v in _turn(atan2(d*rot.forward.x, -d*rot.right.x))]
    triple = name == "triple_touch"
    # Correct pitch before the last setup touch on longer chains. A
    # late adjustment cannot raise a hit arriving below the backboard.
    # The third setup can also require a shorter or longer pursuit.
    trims, burns, lifts = {
        "double_touch": ((6,), (7,), (0.,)),
        "triple_touch": ((7,), (10,), (.83, .815, .78, .75, .85)),
        "quad_touch": ((10, 11, 12, 9), (15, 16, 13, 14), (0.,)),
    }[name]
    angles = (0., -.1, -.2, -.4, .2, .4, -.8, .8, -.6, .6, .1, -1., 1.)
    # Prefer the same simple inputs on similar feeds, but try a different
    # release if the candidate failed in the independent full-field run.
    offset = variant % 3
    fallback = None
    for offset_tick, burn, lift, angle in product(
            trims, burns, lifts[offset:] + lifts[:offset], angles[offset:] + angles[:offset]):
        trim = start+offset_tick
        stop = start+burn
        plan = [Controls(yaw=yaw[i] if i < len(yaw) else 0., boost=start <= i < stop)
                for i in range(stop + 23)]
        if triple:
            plan[start] = Controls(pitch=_analog(lift), boost=True)
        plan[trim] = Controls(pitch=_analog(angle), boost=True)
        if fallback is None:
            fallback = plan, trim
        if _project(frame, plan, _TOUCHES[name])[0] <= 1.:
            break
    else:
        plan, trim = fallback
    correction = plan[trim]

    def adjust(now):
        # Only follow through if the first hit sent the ball upfield.
        return correction if d*now.velocity[1] > 800 else Controls()

    plan[trim] = adjust
    return plan
