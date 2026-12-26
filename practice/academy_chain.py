"""Instructor inputs for separated airborne contacts and a board finish."""
from math import atan2

import RocketSim as rs

from arena import Controls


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
    yaw = _turn(atan2(d*rot.forward.x, -d*rot.right.x))
    triple = name == "triple_touch"
    # A steeper second hit can carry the rebound over the car. Give
    # slower approaches a flatter option on the last attempt.
    if triple:
        fallback = .75 if start >= 17 else .78
        tilt = (.83, .815, fallback if d * m.vel[1] < 1210 else .85)[variant % 3]
    else:
        tilt = (0., .08, -.12)[variant % 3]
    stop = start + {"double_touch": 7, "triple_touch": 10, "quad_touch": 15}[name]
    plan = [Controls(yaw=yaw[i] if i < len(yaw) else 0., boost=start <= i < stop)
            for i in range(stop + 23)]
    if double:
        if variant:
            # Change the angle only once the first hit has sent the
            # ball upfield. A slight dip or lift changes the finish.
            def trim(now):
                pitch = (-.12 if variant == 1 else .12) if now.velocity[1]*d > 800 else 0.
                return Controls(pitch=pitch, boost=True)
            plan[stop-1] = trim
        return plan
    if triple:
        plan[start] = Controls(pitch=tilt, boost=True)
    if variant:
        # Check the last approach. Coast if we have already caught up
        # with the ball to leave space for its return from the board.
        def adjust(now):
            closing = d * (now.me.vel[1] - now.velocity[1])
            return Controls(pitch=0. if triple else tilt, boost=closing < -500)
        plan[stop] = adjust
    return plan
