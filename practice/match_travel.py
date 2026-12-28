"""Acceleration dodges on open routes, with room to steer after landing."""
from dataclasses import dataclass
from math import cos, hypot, sin

from arena import Controls, Vec
from match_execution import _PAD
from match_guard import incoming
from match_policy import goal_lane
from neural_intercept import intercepts


@dataclass(slots=True)
class Travel:
    start: float
    ball: Vec
    velocity: Vec
    fired: bool = False
    released: bool = False
    boost: bool = False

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
            if tick >= 13 and (goal_lane(frame, 1-me.team) or incoming(frame) or _blocked(frame, 1.15)):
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
        # A short push before rotating costs about four boost. Never burn
        # through the part of the flip when the nose faces backwards.
        thrust = self.boost and tick < 13 and frame.me.boost > 0.
        if tick < 8:
            return Controls(throttle=1., jump=True, boost=thrust)
        if 13 <= tick < 20 and self.released:
            self.fired = True
            return Controls(throttle=1., pitch=-1., jump=True)
        self.released = True
        return Controls(throttle=1., boost=thrust)


def _blocked(frame, duration, burst=False):
    """Screen the actual flight corridor for moving cars and the ball."""
    me = frame.me
    x, y = me.pos[:2]
    c, s = cos(me.yaw), sin(me.yaw)
    vx, vy = me.vel[:2]
    impulse = min(615. if burst else 510., 2300.-vx*c-vy*s)

    def crossing(pos, vel, radius):
        rx, ry = pos[0]-x, pos[1]-y
        ux, uy = vel[0]-vx-impulse*c, vel[1]-vy-impulse*s
        t = min(duration, max(0., -(rx*ux+ry*uy)/max(1., ux*ux+uy*uy)))
        return hypot(rx+t*ux, ry+t*uy) < radius

    if (crossing(frame.ball, frame.velocity, 440.) or
            any(crossing(car.pos, car.vel, 360.) for car in frame.others if not car.demolished)):
        return True
    # The live packet can also show a return off the wall that a linear
    # crossing check misses.
    for t, ball in frame.prediction:
        if t > duration:
            break
        if hypot(ball[0]-x-t*(vx+impulse*c), ball[1]-y-t*(vy+impulse*s)) < 440.:
            return True
    return False


def travel(frame, key, hit, *, target=None, support=False):
    """One dodge per decision. Recheck the full lane after every landing."""
    me = frame.me
    pad = key in _PAD
    if (frame.kickoff or frame.touched or me.demolished or not me.grounded
            or frame.flip_available is not True or me.pos[2] > 30
            or me.boost > (42. if support else 32.) or abs(me.vel[2]) > 90.
            or abs(me.pitch)+abs(me.roll) > .10 or abs(me.angular[2]) > .82
            or hypot(*me.angular[:2]) > .9 or hit.time <= 1.40):
        return None
    if support:
        if (target is None or target[2] > 100. or hit.point[2] > 240. and hit.time < 2.
                or not pad and key not in ("defense", "positioning", "pathing", "joint_pass")
                or not any(c.team == me.team and not c.demolished for c in frame.others)):
            return None
    elif (hit.point[2] > 240. or not pad and key not in (
            "speed_flip", "sonic_flip", "diagonal_flip", "speed", "pathing",
            "trajectory", "car_control", "pacing", "challenge",
            "power_shot", "ground", "placement", "direction", "flip_shot")):
        return None
    c, s = cos(me.yaw), sin(me.yaw)
    x, y, _ = me.pos
    vx, vy, _ = me.vel
    speed = vx*c+vy*s
    # A first dodge from throttle speed generally lands around 1900.
    # Leave the second available once the wheels have settled, but avoid
    # losing steering for a marginal gain near the speed cap.
    if not 850. <= speed <= 2025. or abs(vy*c-vx*s) > 125.:
        return None
    # RocketSim lands the dodge in 1.20-1.25s. Reserve steering room for
    # a challenge, or a complete braking distance at the support target.
    burst = me.boost >= 18 and speed < 1660.
    peak = min(2300., speed+560.+(110. if burst else 0.))
    runway = 1.25*peak + (peak*peak/7000.+180. if support or pad else 350.)

    def aligned(point):
        dx, dy = point[0]-x, point[1]-y
        ahead, side = dx*c+dy*s, dy*c-dx*s
        return ahead >= runway and abs(side) <= min(.18*ahead, 290.+.33*(ahead-runway))

    if target is not None and not aligned(target):
        return None
    if pad and (target is None or not any((px, py) == target[:2] and wait <= hypot(px-x, py-y)/2300.
                                          for px, py, _, wait in frame.pads)):
        return None
    if (abs(x+c*runway) > 3600. or abs(y+s*runway) > 4600.
            or abs(x+c*runway)+abs(y+s*runway) > 7400.):
        return None
    d = me.direction
    if support:
        # A wide switch or a run upfield to support is safe only behind
        # the play. Keep room for the ball coming back toward our goal.
        by, vy_ball = d*frame.ball[1], d*frame.velocity[1]
        if d*target[1] > min(2050., by-480.):
            return None
        if s*d > -.45:
            if (by < -1400. or d*target[1] > by+min(0., 1.3*vy_ball)-680.):
                return None
            hits = intercepts(frame).values()
            ours = min(h.time for h in hits if h.car.team == me.team)
            if any(h.car.team != me.team and h.time < min(1.5, ours+.15) for h in hits):
                return None
    elif pad:
        # A planned pickup must not strand the first car in the air while
        # an opponent is about to play the ball.
        if any(h.car.team != me.team and h.time < 1.4 for h in intercepts(frame).values()):
            return None
    else:
        if not aligned(hit.point):
            return None
        bx, by = frame.ball[0]-x, frame.ball[1]-y
        ahead = bx*c+by*s
        motion = frame.velocity[0]*c+frame.velocity[1]*s
        if ahead < 1100. or ahead+max(0., motion)*1.1 < runway-300.:
            return None
        # Recover from deep behind play even if a rival is already there.
        retreat = (s*d < -.72 and (hit.point[0]-x)*c+(hit.point[1]-y)*s > runway+1500.
                   and ahead > runway+1500.)
        # In a duel there is no covering teammate. Keep the wheels down
        # when their first touch could beat the end of our recovery.
        margin = 1.65 if len(frame.others) == 1 else 1.30
        if not retreat and any(other.car.id != me.id and other.time < margin
                               for other in intercepts(frame).values()):
            return None
    if goal_lane(frame, 1-me.team) or incoming(frame) or _blocked(frame, 1.28, burst):
        return None
    return Travel(frame.time, frame.ball, frame.velocity, boost=burst)
