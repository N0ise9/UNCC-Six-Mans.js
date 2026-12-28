"""Carry a reachable high intercept through a grounded takeoff and powered climb."""
from dataclasses import dataclass
from math import atan2, cos, dist, hypot, sin

from arena import Controls
from match_policy import goal_lane


def local(car, x, y, z):
    """Forward, right and up components, including wall and inverted play."""
    cy, sy = cos(car.yaw), sin(car.yaw)
    cp, sp = cos(car.pitch), sin(car.pitch)
    cr, sr = cos(car.roll), sin(car.roll)
    ahead, side = cy*x+sy*y, cy*y-sy*x
    up = cp*z-sp*ahead
    return cp*ahead+sp*z, cr*side-sr*up, sr*side+cr*up


def _clip(x):
    return min(1., max(-1., x))


def _ball(f, t):
    """Short free flight only. A bounce invalidates this launch."""
    x, y, z = f.ball
    vx, vy, vz = f.velocity
    lead = t*(1.-.015*t)
    return x+vx*lead, y+vy*lead, z+vz*lead-325*t*t


@dataclass(slots=True)
class Climb:
    start: float
    eta: float
    ball: tuple
    velocity: tuple
    danger: bool
    offset: tuple
    released: bool = False
    second: bool | None = None

    def active(self, f):
        t = f.time-self.start
        if (not 0 <= t < self.eta+.09 or f.kickoff or f.touched or f.me.demolished
                or t > .08 and f.me.grounded):
            return False
        if not self.danger and goal_lane(f, 1-f.me.team):
            return False
        vx, vy, vz = self.velocity
        return (dist(f.velocity, (vx, vy, vz-650*t)) < 400
                and dist(f.ball, _ball(self, t)) < 130.
                and dist(f.me.pos, _ball(f, max(0., self.eta-t))) < 2300.*max(0., self.eta-t)+215.)

    def command(self, f):
        me = f.me
        t = f.time-self.start
        tick = round(t*120.)
        dt = max(.06, self.eta-t)
        bx, by, bz = _ball(f, dt)
        x, y, z = me.pos
        vx, vy, vz = me.vel
        ex = bx-x-vx*dt+self.offset[0]
        ey = by-y-vy*dt+self.offset[1]
        ez = bz-z-vz*dt+325.*dt*dt-18.+self.offset[2]
        # Subtract only the impulses still to come. The current velocity
        # already includes every previous jump tick and boost expenditure.
        if not tick:
            ez -= 292.*dt
        if tick < 24:
            hold = min(dt, .2-t)
            ez -= 1430.*hold*(dt-.5*hold)
        if tick <= 27:
            after = max(0., dt-(.225-t))
            ex += 58.*cos(me.yaw)*after
            ey += 58.*sin(me.yaw)*after
            ez -= 284.*after
        fore, side, up = local(me, ex, ey, ez)
        roll_rate, pitch_rate, yaw_rate = local(me, *me.angular)
        # One angular error split across the local axes. Independent yaw
        # atan2s can command a full turn when the target is directly overhead.
        error = hypot(side, up)
        gain = atan2(error, fore)/max(5., error)
        pitch = _clip(4.5*up*gain + .48*pitch_rate)
        yaw = _clip(3.8*side*gain - .5*yaw_rate)
        boost = me.boost > 0 and fore > max(22., .77*error)
        # Air throttle still adds acceleration. When projected travel would
        # pass under the ball, slow the car to keep the touch on its nose.
        # Wheel contact can persist for several ticks after a successful jump.
        throttle = -1. if fore < 0. and tick > 1 and (not me.grounded or vz > 125.) else 1.
        # A neutral second press must follow an actual release, including
        # when a live client skips one or more of the release packets.
        if 27 <= tick < 31 and self.released:
            if self.second is None:
                self.second = f.flip_available is not False
            if self.second:
                return Controls(throttle=throttle, jump=True, boost=boost)
        self.released |= tick >= 24
        return Controls(throttle=throttle, pitch=pitch, yaw=yaw, roll=_clip(.16*roll_rate),
                        jump=tick < 24, boost=boost)


def launch(f, hit, target, rival):
    """Check the early race estimate against momentum, turning time and fuel."""
    me = f.me
    if (not me.grounded or me.demolished or me.pos[2] > 48 or f.flip_available is False
            or f.kickoff or f.touched or not .45 <= hit.time <= 1.35
            or abs(me.roll)+abs(me.pitch) > .18 or dist(hit.point, _ball(f, hit.time)) > 120.):
        return
    x, y, z = me.pos
    vx, vy, _ = me.vel
    c, s = cos(me.yaw), sin(me.yaw)
    best = None
    # Try slightly later contacts when the first estimate spends more
    # vertical thrust than the car can deliver before it pitches up.
    for step in range(7):
        t = hit.time+step*.04
        if t > 1.35 or rival and t > rival.time+.12:
            break
        bx, by, bz = _ball(f, t)
        if not 285 < bz < 1700 or abs(bx) > 3900 or abs(by) > 5030:
            break
        # Full first jump, 0.2 s hold, then a second jump at tick 27
        # with the nose slightly raised (about 58 back and 284 up).
        dx = bx-x-vx*t+58.*(t-.225)*c
        dy = by-y-vy*t+58.*(t-.225)*s
        dz = bz-z-(292.*t+279.*(t-.1)+284.*(t-.225)-325.*t*t)-18.
        ahead, side = dx*c+dy*s, dy*c-dx*s
        if ahead < -120. or abs(side) > 240.:
            continue
        turn = .35*min(1., atan2(hypot(side, max(0., dz)), max(1., ahead)))
        powered = max(0., t-turn)
        fuel = min(me.boost*.03, powered)
        gap = hypot(dx, dy, dz)
        missing = gap-1020.*fuel*(powered-.5*fuel)
        if missing > 110.:
            continue
        cost = max(missing, 0.) + gap*.25 + 120.*(t-hit.time)
        if best is None or cost < best[0]:
            best = cost, t
    if best is not None:
        # Retain the policy's approach direction but not the full ground
        # staging offset, which can put the nose outside the contact radius.
        scale = min(1., 20./max(1., dist(hit.point, target)))
        offset = tuple((a-b)*scale for a, b in zip(target, hit.point))
        return Climb(f.time, best[1], f.ball, f.velocity, goal_lane(f, 1-me.team), offset)
