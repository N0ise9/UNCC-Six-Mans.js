"""Last half-second of an approach. Use only the live ball and car motion."""
from dataclasses import dataclass
from math import cos, hypot, sin, sqrt

from arena import Controls
from match_execution import _PAD, _SAVE
from neural_intercept import HORIZON


def clip(x):
    return min(1., max(-1., x))


def crossing(frame):
    """Estimate when the front bumper crosses the near face of the moving ball.

    Resolve lateral error at the crossing, rather than assuming all relative
    motion closes the straight-line gap. Reject bounces off the side walls.
    """
    me = frame.me
    x, y, z = frame.ball
    dx, dy = x-me.pos[0], y-me.pos[1]
    if dx*dx+dy*dy > 2400**2 or z > 1000:
        return
    c, s = cos(me.yaw), sin(me.yaw)
    ahead = c*dx+s*dy
    vx, vy, vz = frame.velocity
    ux, uy = me.vel[0]-vx, me.vel[1]-vy
    closing = c*ux+s*uy
    if ahead < 135 or closing < 390:
        return
    # During the hop the car keeps its momentum. Only budget thrust
    # for the portion affordable at the current fuel level.
    t = (ahead-137.)/closing
    if t > .75:
        return
    burn = min(max(t, 0.), me.boost*.03, max(0., (2300.-hypot(*me.vel[:2]))*.001))
    t = (ahead-137.+495.*burn*burn)/(closing+990.*burn)
    if not .018 < t < .56:
        return
    side = c*(dy-uy*t)-s*(dx-ux*t)
    if abs(side) > 165 or abs(x+vx*t) > 3990 or abs(y+vy*t) > 5050:
        return
    height = z+vz*t-325.*t*t
    if height < 93.:
        landing = sqrt(max(0., vz*vz+1300.*(z-93.)))
        rebound = t-max(0., (vz+landing)/650.)
        height = max(93., 93.+rebound*(.6*landing-325.*rebound))
    return t, side, height, closing


@dataclass(slots=True)
class Jump:
    start: float
    hold: int
    second: int
    pitch: float
    yaw: float
    boost: bool
    impulse: bool | None = None

    def active(self, f):
        ticks = round(120*(f.time-self.start))
        return (not f.kickoff and not f.me.demolished and 0 <= ticks < self.second+7
                and (ticks < 10 or not f.me.grounded))

    def command(self, f):
        ticks = round(120*(f.time-self.start))
        thrust = self.boost and f.me.boost > 0 and not f.touched and hypot(*f.me.vel) < 2220.
        if ticks < self.hold:
            return Controls(1., jump=True, boost=thrust)
        if ticks < self.second:
            return Controls(1., boost=thrust)
        # Decide once at the rising edge. A late bump or ricochet can make
        # the originally intended dodge harmful. Save the flip in that case.
        if self.impulse is None:
            dx, dy = f.ball[0]-f.me.pos[0], f.ball[1]-f.me.pos[1]
            self.impulse = (f.flip_available is not False and not f.touched and
                            dx*cos(f.me.yaw)+dy*sin(f.me.yaw) > 0 and hypot(dx, dy) < 570)
        if self.impulse:
            return Controls(1., pitch=self.pitch, yaw=self.yaw, jump=True)
        return Controls(1.)


def launch(f, key, hit, rival, timing):
    """A short jump can reach a low bounce without committing to a high aerial."""
    me = f.me
    if (not me.grounded or f.flip_available is False or f.touched or f.kickoff or
            me.pos[2] > 35 or abs(me.angular[2]) > 1.9 or me.demolished or
            key in _PAD or key in ("demo", "avoid_demo", "recovery", "positioning",
                                   "driving", "fake_challenge", "defense")):
        return
    result = crossing(f)
    if not result:
        return
    t, side, height, closing = result
    if abs(side) > 106 or height > 345 or (hit.time < .5 and abs(hit.time-t) > .25):
        return
    contested = rival is not None and rival.time < t+.29
    clearance = key in _SAVE
    # Preserve a soft first touch with time and space. Do not pop a carry
    # or flip an uncontested ball towards our own net.
    if not (contested or clearance):
        if (closing < 780 or (key in ("catch", "ground_dribble", "control", "bounce_dribble")
                              and closing < 1200)
                or sin(me.yaw)*me.direction < -.25):
            return
    if height < 143 and not (contested or clearance or key in ("power_shot", "flip_shot")):
        return
    # Target an impact slightly below the equator of the ball. Height above
    # the resting chassis is ~87 at 0.2s and ~153 at 0.36s when jump is held.
    latest = min(.52, .139+max(0., height-144.)*.00177)+.03*timing
    if t > latest+.034 or t < .044 or height > 149.+385.*t+260.*max(0., t-.21):
        return
    high = height > 265.
    second = 26 if high else max(6, round(120*t)-4)
    hold = min(23, second-3, max(3, round((height-98.)*.18)))
    return Jump(f.time, hold, second, 0. if high else -1.,
                0. if high else .76*clip(side/100.), closing < 2150 and abs(side) < 82)


def contain(f, hit, rival):
    """There is no race to a point that neither car can reach."""
    if hit.time < HORIZON or not f.me.grounded or f.me.pos[2] > 55:
        return
    d = f.me.direction
    if rival and rival.time < HORIZON:
        return
    x = max(-3900., min(3900., f.ball[0]+.55*f.velocity[0]))
    y = max(-4930., min(4930., f.ball[1]+.55*f.velocity[1]))
    depth = 900.
    # Cover the path from the expected touch to goal. If the ball is
    # already crossing our line, meet it inside the mouth of the goal.
    net = max(1., hypot(x, y+5120.*d))
    part = min(.8, depth/net)
    return x*(1.-part), d*max(-4980., d*y*(1.-part)-5120.*part), 17.
