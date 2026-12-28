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
    released: bool = False

    def active(self, frame):
        me = frame.me
        elapsed = frame.time-self.start
        tick = round(120*elapsed)
        # Wheel contact can persist for several ticks after takeoff.
        if (not 0 <= elapsed < 1.38 or frame.kickoff or frame.touched or me.demolished
                or tick >= 10 and me.grounded):
            return False
        if not self.fired:
            if tick >= 20 or frame.flip_available is False:
                return False
            # Recheck cross traffic at the last point we can withhold the
            # impulse. The other car may have turned during the first jump.
            if tick >= 13 and (goal_lane(frame, 1-me.team) or _blocked(frame, 1.15)):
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
        if 13 <= tick < 20 and self.released:
            self.fired = True
            return Controls(throttle=1., pitch=-1., jump=True)
        self.released = True
        return Controls(throttle=1.)


def _blocked(frame, duration):
    """Screen the actual flight corridor for moving cars and the ball."""
    me = frame.me
    x, y = me.pos[:2]
    c, s = cos(me.yaw), sin(me.yaw)
    vx, vy = me.vel[:2]
    impulse = min(475., 2300.-vx*c-vy*s)

    def crossing(pos, vel, radius):
        rx, ry = pos[0]-x, pos[1]-y
        ux, uy = vel[0]-vx-impulse*c, vel[1]-vy-impulse*s
        t = min(duration, max(0., -(rx*ux+ry*uy)/max(1., ux*ux+uy*uy)))
        return hypot(rx+t*ux, ry+t*uy) < radius

    return (crossing(frame.ball, frame.velocity, 440.) or
            any(crossing(car.pos, car.vel, 360.) for car in frame.others if not car.demolished))


def travel(frame, key, hit, *, target=None, support=False):
    """One dodge per decision. Recheck the full lane after every landing."""
    me = frame.me
    if support:
        if (target is None or key not in ("defense", "positioning", "pathing")
                or not any(c.team == me.team and not c.demolished for c in frame.others)):
            return None
    elif (key not in ("speed_flip", "speed", "pathing", "trajectory", "car_control", "pacing", "challenge")
          or hit.time <= 1.35 or hit.point[2] > 275.):
        return None
    if (frame.kickoff or frame.touched or me.demolished or not me.grounded
            or frame.flip_available is not True or me.pos[2] > 30
            or me.boost > 15 or abs(me.vel[2]) > 90.
            or abs(me.pitch)+abs(me.roll) > .10 or abs(me.angular[2]) > .50
            or hypot(*me.angular[:2]) > .9):
        return None
    c, s = cos(me.yaw), sin(me.yaw)
    x, y, _ = me.pos
    vx, vy, _ = me.vel
    speed = vx*c+vy*s
    # A first dodge from throttle speed generally lands around 1900.
    # Leave the second available once the wheels have settled, but avoid
    # losing steering for a marginal gain near the speed cap.
    if not 1100. <= speed <= 2025. or abs(vy*c-vx*s) > 95.:
        return None
    # RocketSim lands the dodge in 1.20-1.25s. Reserve steering room for
    # a challenge, or a complete braking distance at the support target.
    peak = min(2300., speed+540.)
    runway = 1.25*peak + (peak*peak/7000.+180. if support else 350.)

    def aligned(point):
        dx, dy = point[0]-x, point[1]-y
        ahead, side = dx*c+dy*s, dy*c-dx*s
        return ahead >= runway and abs(side) <= min(425., .13*ahead)

    if (target is not None and not aligned(target)) or goal_lane(frame, 1-me.team):
        return None
    if (abs(x+c*runway) > 3600. or abs(y+s*runway) > 4600.
            or abs(x+c*runway)+abs(y+s*runway) > 7400.):
        return None
    if support:
        # Rotate to the actual assigned cover point. Never substitute a
        # distant ball for that point or dive forward into a passing lane.
        d = me.direction
        if (s*d > -.72 or target[2] > 100. or d*target[1] > min(650., d*frame.ball[1]-480.)
                or _blocked(frame, 1.28)):
            return None
        return Travel(frame.time, frame.ball, frame.velocity)
    # Even when driving toward a distant contact, respect a different
    # intermediate target such as a planned pad stop.
    if not aligned(hit.point):
        return None
    bx, by = frame.ball[0]-x, frame.ball[1]-y
    if bx*c+by*s < runway-300.:
        return None
    # Another player can reach a distant ball during our retreat. We can
    # still run toward our own end if already far behind the play.
    retreat = (s*me.direction < -.72 and (hit.point[0]-x)*c+(hit.point[1]-y)*s > runway+1500.
               and bx*c+by*s > runway+1500.)
    if not retreat and any(other.car.id != me.id and other.time < 1.3
                           for other in intercepts(frame).values()):
        return None
    if _blocked(frame, 1.28):
        return None
    return Travel(frame.time, frame.ball, frame.velocity)
