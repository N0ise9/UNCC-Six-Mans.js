"""Straight, low-fuel travel dodge for an open approach in match play."""
from dataclasses import dataclass
from math import cos, hypot, sin

from arena import Controls, Vec
from match_policy import goal_lane
from neural_intercept import intercepts


@dataclass(slots=True)
class Travel:
    start: float
    ball: Vec
    velocity: Vec
    fired: bool = False

    def active(self, frame):
        me = frame.me
        elapsed = frame.time-self.start
        tick = round(120*elapsed)
        # Wheel contact can persist for several ticks after takeoff.
        if (not 0 <= elapsed < 1.38 or frame.kickoff or frame.touched or me.demolished
                or tick >= 10 and me.grounded):
            return False
        if not self.fired and (tick >= 20 or frame.flip_available is False):
            return False
        # Release the motor to replan after a deflection, wall bounce or bump.
        # Use horizontal velocity since a vertical bounce can be routine.
        vx, vy, _ = self.velocity
        return (hypot(frame.velocity[0]-vx, frame.velocity[1]-vy) < 650.
                and hypot(frame.ball[0]-self.ball[0]-vx*elapsed,
                          frame.ball[1]-self.ball[1]-vy*elapsed) < 390.
                and abs(me.angular[2]) < 2.)

    def command(self, frame):
        """Called after active() on each physics tick, including the first."""
        tick = round(120*(frame.time-self.start))
        if tick < 8:
            return Controls(throttle=1., jump=True)
        if 13 <= tick < 20:
            self.fired = True
            return Controls(throttle=1., pitch=-1., jump=True)
        return Controls(throttle=1.)


def travel(frame, key, hit):
    """Commit only where a forward dodge leaves steering room after landing."""
    me = frame.me
    if (key not in ("speed_flip", "speed", "pathing", "trajectory")
            or frame.kickoff or frame.touched or me.demolished or not me.grounded
            or frame.flip_available is not True or me.pos[2] > 30
            or me.boost > (15 if key == "speed_flip" else 7)
            or abs(me.pitch)+abs(me.roll) > .10 or abs(me.angular[2]) > .50
            or hit.time <= 1.35 or hit.point[2] > 275.):
        return None
    c, s = cos(me.yaw), sin(me.yaw)
    x, y, _ = me.pos
    vx, vy, _ = me.vel
    speed = vx*c+vy*s
    if not 1100. <= speed <= 1775. or abs(vy*c-vx*s) > 85.:
        return None
    dx, dy = hit.point[0]-x, hit.point[1]-y
    ahead, side = dx*c+dy*s, dy*c-dx*s
    # The measured flight is about 1.2 s with a 500 uu/s impulse at 0.11 s.
    # Include both landing clearance and margin for a slightly longer flight.
    runway = speed*1.25+925.
    if ahead < runway or abs(side) > min(410., .13*ahead) or goal_lane(frame, 1-me.team):
        return None
    if (abs(x+c*runway) > 3600. or abs(y+s*runway) > 4600.
            or abs(x+c*runway)+abs(y+s*runway) > 7400.):
        return None
    # A forecast can extend beyond our reach. Only trust a distant lane
    # when the current ball also leaves room for the complete flight.
    bx, by = frame.ball[0]-x, frame.ball[1]-y
    if bx*c+by*s < runway-300.:
        return None
    # Another player can reach a distant ball during our retreat. We can
    # still run toward our own end if already far behind the play.
    retreat = (s*me.direction < -.72 and ahead > runway+1500.
               and bx*c+by*s > runway+1500.)
    # Account for a crossing opponent or teammate before losing steering.
    for other in intercepts(frame).values():
        if other.car.id == me.id:
            continue
        if other.time < 1.3 and not retreat:
            return None
        rx, ry = other.car.pos[0]-x, other.car.pos[1]-y
        ux, uy = other.car.vel[0]-vx-460.*c, other.car.vel[1]-vy-460.*s
        t = min(1.25, max(0., -(rx*ux+ry*uy)/max(1., ux*ux+uy*uy)))
        if hypot(rx+t*ux, ry+t*uy) < 360.:
            return None
    return Travel(frame.time, frame.ball, frame.velocity)
