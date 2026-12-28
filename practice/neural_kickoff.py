"""Team-relative kickoff assignments for practice and local Soccar games."""
from dataclasses import replace
from math import atan2, cos, hypot, sin

from arena import Controls


def kickoff_priority(car, ball):
    """Closest goes. Looking upfield, left is +X for Blue and -X for Orange."""
    x, y, _ = car.pos
    return hypot(x - ball[0], y - ball[1]), -car.direction * x, car.id


def kickoff_role(start):
    """Keep the spawn decision fixed through the approach, including ties."""
    me = start.me
    priority = kickoff_priority(me, start.ball)
    return sum(kickoff_priority(c, start.ball) < priority for c in start.others
               if c.team == me.team and not c.demolished)


# Some LAN seats can receive their first packet a few physics steps later.
# Resolve small amounts of movement back to the same five Soccar spawns.
_SPAWNS = ((2048, -2560), (-2048, -2560), (256, -3840), (-256, -3840), (0, -4608))


def _spawn(car):
    x, y, _ = car.pos
    d = car.direction
    for sx, sy in _SPAWNS:
        if hypot(d*x - sx, d*y - sy) <= 120:
            return replace(car, pos=(d*sx, d*sy, car.pos[2]))
    return None


def spawn_role(frame):
    """Use the original mirrored spawns even if a client's first tick is late."""
    mates = [c for c in frame.others if c.team == frame.me.team and not c.demolished]
    own = _spawn(frame.me)
    others = tuple(_spawn(c) for c in mates)
    if own is None or None in others:
        return kickoff_role(frame)
    return kickoff_role(replace(frame, me=own, others=others, ball=(0., 0., frame.ball[2])))


class TeamKickoff:
    """One opening assignment per live seat, including human teammates."""

    def __init__(self):
        self.start = self.role = None

    def finished(self, frame):
        return (not frame.kickoff or frame.touched or frame.me.demolished
                or hypot(*frame.ball[:2]) > 1 or hypot(*frame.velocity) > 5
                or (self.start is not None and
                    (frame.scores != self.start.scores or frame.me.id != self.start.me.id
                     or frame.me.team != self.start.me.team or not 0 <= frame.time-self.start.time < 3)))

    def apply(self, frame, controls):
        if self.finished(frame):
            self.start = self.role = None
            return controls
        if self.start is None:
            team = [c for c in frame.others if c.team == frame.me.team and not c.demolished]
            if not team:
                return controls
            own = _spawn(frame.me)
            others = [_spawn(c) for c in team]
            if own is None or None in others:
                return controls
            self.start = replace(frame, me=own, others=tuple(others), ball=(0, 0, frame.ball[2]))
            self.role = kickoff_role(self.start)
        return kickoff_target(frame, self.start, frame.time - self.start.time, role=self.role) or controls


def _steer(car, dx, dy, dead_zone):
    fx, fy = cos(car.yaw), sin(car.yaw)
    error = atan2(fx*dy - fy*dx, fx*dx + fy*dy) - .07*car.angular[2]
    return float((error > dead_zone) - (error < -dead_zone))


def kickoff_target(frame, start, elapsed, *, role=None):
    """Propose one 15 Hz action from a kickoff start and the current observation."""
    me = frame.me
    if (not start.kickoff or not frame.kickoff or me.id != start.me.id or me.demolished
            or me.team != start.me.team or not 0 <= elapsed < 3.):
        return None

    if role is None:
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
