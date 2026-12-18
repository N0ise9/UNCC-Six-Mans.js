"""Kickoff demonstrations for simulated practice. Never override an assessed policy."""
from math import atan2, cos, hypot, sin

from arena import Controls


def kickoff_role(start):
    """Keep the spawn decision fixed through the approach, including ties."""
    me = start.me
    team = (me, *[c for c in start.others if c.team == me.team and not c.demolished])

    def priority(car):
        x, y, _ = car.pos
        return round(hypot(x, y)), -me.direction * x, car.id

    return sorted(team, key=priority).index(me)


def _steer(car, dx, dy, dead_zone):
    fx, fy = cos(car.yaw), sin(car.yaw)
    error = atan2(fx*dy - fy*dx, fx*dx + fy*dy) - .07*car.angular[2]
    return float((error > dead_zone) - (error < -dead_zone))


def kickoff_target(frame, start, elapsed):
    """Propose one 15 Hz action from a kickoff start and the current observation."""
    me = frame.me
    if (not start.kickoff or not frame.kickoff or me.id != start.me.id or me.demolished
            or me.team != start.me.team or not 0 <= elapsed < 3.):
        return None

    role = kickoff_role(start)
    x, y, _ = me.pos
    if role:
        # Second car trails the taker. The last car protects the center,
        # moving inside instead of racing the taker from a tied spawn.
        if not me.grounded:
            return None
        tx = 0.
        ty = me.direction * (-1450 if role == 1 else -3500)
        dx, dy = tx - x, ty - y
        gap = hypot(dx, dy)
        forward = (me.vel[0] * dx + me.vel[1] * dy) / max(gap, 1.)
        brake = forward > 350 and gap < 220 + forward**2 / 5500
        throttle = -1. if brake else float(gap > 250)
        return Controls(throttle=throttle, steer=_steer(me, dx, dy, .13))

    # The diagonal and offset angles differ by one steering interval.
    # Face the ball early and drive across the small pad before flipping.
    sx = start.me.pos[0] * me.direction
    tick = round(elapsed * 15)
    diagonal = abs(sx) > 1000
    steer = 0.
    if abs(sx) > 100 and tick == int(diagonal):
        steer = (-1. if diagonal else 1.) * (1. if sx > 0 else -1.)
    elif tick > 2 and me.grounded:
        # Correct a learner that drifts off the demonstrated line.
        steer = _steer(me, -x, -y, .15)

    # Boost to near cruising speed, tap, release, then forward dodge.
    # Cut boost while inverted and resume it as the wheels come down.
    launch = 10 if abs(sx) < 100 else 12
    phase = tick - launch
    return Controls(throttle=1., steer=steer, boost=phase < 5 or phase >= 10,
                    jump=phase in (0, 2), pitch=-1. if phase == 2 else 0.)
