"""Estimate the scoring deadline and choose a block from current observations only."""
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, dist, hypot, pi, sin

from arena import Controls
from neural_intercept import Intercept, _drive


@lru_cache(maxsize=1)
def _predictor():
    from simulation import _init_field, rs
    _init_field()
    return rs, rs.BallPredictor()


@lru_cache(maxsize=128)
def _path(ball, velocity, spin, d):
    # Only pay for the detailed physics forecast near a plausible threat.
    # Do not use a minimum shot speed. A ball rolling across the line matters.
    x, y, _ = ball
    vx, vy, _ = velocity
    speed = -vy*d
    remaining = 5216.+d*y
    if speed <= 0 or remaining <= 0 or remaining > 3.1*speed+120.:
        return ()
    eta = min(3., remaining/speed)
    if abs(x+vx*eta) > 1200.+500.*eta and abs(x)+abs(vx)*eta < 3940.:
        return ()
    rs, predictor = _predictor()
    state = rs.BallState(pos=rs.Vec(*ball), vel=rs.Vec(*velocity), ang_vel=rs.Vec(*spin))
    # Invalidate internal history across arenas. One result serves every
    # teammate and every decision layer observing the same ball.
    rows = predictor.get_ball_prediction(state, 1000, min(91, int(eta*38)+10), 4)
    line = rs.RLConst.SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + rs.RLConst.BALL_COLLISION_RADIUS_SOCCAR
    for i, row in enumerate(rows):
        if -d*row.pos.y >= line:
            if not i:
                return ()
            # Never aim behind the scoring plane, even when a fast shot
            # travels almost two car lengths between forecast samples.
            last = rows[i-1].pos
            fraction = (-d*line-last.y)/(row.pos.y-last.y)
            end = tuple(a+(b-a)*fraction for a, b in zip(last.as_tuple(), row.pos.as_tuple()))
            trace = tuple((k/30., s.pos.as_tuple(), s.vel.as_tuple()) for k, s in enumerate(rows[:i]))
            return (*trace, ((i-1+fraction)/30., end, row.vel.as_tuple()))
    return ()


def incoming(f):
    if f.kickoff:
        return ()
    return _path(f.ball, f.velocity, f.spin or (0., 0., 0.), f.me.direction)


@lru_cache(maxsize=128)
def intercept(car, path):
    """Earliest viable block, or the smallest remaining miss before the goal."""
    vx, vy, vz = car.vel
    c, s = cos(car.yaw), sin(car.yaw)
    forward = c*vx+s*vy
    best = None
    for t, point, velocity in path[1:]:
        dx, dy, dz = (a-b for a, b in zip(point, car.pos))
        length = max(1., hypot(dx, dy))
        if car.grounded:
            turn = abs(atan2(c*dy-s*dx, c*dx+s*dy))
            reverse = turn > 2.05 and length < 1280 and forward < 500
            if reverse:
                turn = pi-turn
            run = max(0., t-(.20+.00008*abs(forward))*turn)
            closing = (dx*vx+dy*vy)/length
            brake = max(0., -closing)/3500.
            travel = _drive(max(0., closing), run-brake, 0. if reverse else car.boost*.03)
            drift = abs(vx*dy-vy*dx)/length*min(.18, t)
            gap = max(0., length+1750.*brake**2-travel) + .4*drift
            jump = 292.*t+1430.*min(.2, t)*(t-.5*min(.2, t))+285.*max(0., t-.225)-325.*t*t
            lift = min(car.boost*.03, max(0., t-.25))
            height = max(0., dz-max(0., jump)-1020.*lift*max(0., t-.25-.5*lift))
            miss = hypot(gap, height)
        else:
            run = max(0., t-.14)
            fuel = min(car.boost*.03, run)
            miss = max(0., hypot(dx-vx*t, dy-vy*t, dz-vz*t+325.*t*t)-1000.*fuel*(run-.5*fuel))
        # Center the car in the lane. An earlier body block is preferable
        # to a desperate touch on the goal line.
        cost = max(0., miss-105.)+t*85.
        if best is None or cost < best[0]:
            best = cost, miss, Intercept(t, point, velocity, car)
        if miss <= 105.:
            break
    return best


@dataclass(slots=True)
class Block:
    start: float
    hit: Intercept
    steer: float
    launch: bool = False
    released: bool = False
    second: bool | None = None

    def active(self, f):
        dt = f.time-self.start
        if f.kickoff or f.me.demolished or f.touched or dt < 0:
            return False
        if not self.launch:
            return dt < .066
        # Do not abandon a jump when the airborne ETA no longer accounts
        # for its pending second impulse. Abort on a genuine deflection.
        if dt > self.hit.time+.05 or dt > .08 and f.me.grounded:
            return False
        t = self.hit.time-dt
        dx, dy = (p-x-v*t for p, x, v in zip(self.hit.point[:2], f.ball, f.velocity))
        return hypot(dx, dy) < 155.

    def command(self, f):
        car = f.me
        dt = f.time-self.start
        t = max(.01, self.hit.time-dt)
        dx, dy, _ = (a-b for a, b in zip(self.hit.point, car.pos))
        vx, vy, _ = car.vel
        c, s = cos(car.yaw), sin(car.yaw)
        length = hypot(dx, dy)
        forward = vx*c+vy*s
        ahead = dx*c+dy*s
        side = dy*c-dx*s
        if self.launch:
            tick = round(120*dt)
            # Neutral double jump for high balls. Use a dodge into an
            # offset low ball when there isn't enough turning room.
            second = 27 if self.hit.point[2] > 280 else max(5, round(120*self.hit.time)-7)
            hold = min(24, second-3, max(2, round((self.hit.point[2]-90)*.22)))
            thrust = car.boost > 0 and ahead-forward*t > 65 and abs(side) < 180
            if tick < hold:
                return Controls(1., jump=True, boost=thrust)
            if tick < second or not self.released:
                self.released = True
                return Controls(1., boost=thrust)
            if self.second is None:
                self.second = f.flip_available is not False
            if self.second and tick < second+5:
                if self.hit.point[2] > 280:
                    return Controls(1., jump=True, boost=thrust)
                return Controls(1., pitch=-ahead/max(1., length), yaw=side/max(1., length), jump=True)
            return Controls(1., boost=thrust)
        turn = atan2(side, ahead)
        reverse = abs(turn) > 2.05 and length < 1280 and forward < 500
        if reverse:
            turn = atan2(-side, -ahead)
        steering = 4.*turn-.30*car.angular[2]+self.steer
        steer = max(-1., min(1., -steering if reverse else steering))
        # Keep moving through the save. Brake only when momentum would
        # carry us past the lane before the ball arrives.
        crossing = (vx*dx+vy*dy)/max(1., length)
        overshoot = crossing*t > length+125. and crossing > 300
        pedal = -1. if reverse else 1.
        if overshoot:
            pedal = -pedal
        boost = (not reverse and not overshoot and abs(turn) < .42 and car.boost > 0
                 and forward < 2240 and length > forward*t+40.)
        return Controls(pedal, steer, boost=boost, handbrake=abs(turn)>1.3 and abs(forward)>550.)


@dataclass(slots=True)
class Dive:
    """A tested approach, cancelled if the play moves off its forecast."""
    start: float
    path: tuple
    steps: tuple
    contact: int
    pressed: bool = False
    released: bool = False
    second: bool | None = None

    def active(self, f):
        tick = round((f.time-self.start)*120)
        if (f.kickoff or f.me.demolished or f.touched or tick < 0 or tick > self.contact+4
                or tick > 15 and not self.pressed):
            return False
        index = min(len(self.path)-1, round(tick/4))
        _, ball, vel = self.path[index]
        return (dist(f.ball, ball) < 155 and abs(f.velocity[2]-vel[2]) < 500
                and hypot(f.velocity[0]-vel[0], f.velocity[1]-vel[1]) < 440)

    def command(self, f):
        tick = round((f.time-self.start)*120)
        prior_jump = False
        for duration, action in self.steps:
            if tick < duration:
                break
            prior_jump |= action.jump
            tick -= duration
        if action.jump:
            if prior_jump:
                # A late packet may skip the release between presses.
                if not self.pressed or not self.released:
                    self.released = True
                    return Controls(throttle=1.)
                if self.second is None:
                    self.second = f.flip_available is not False
                if not self.second:
                    return Controls(throttle=1.)
            self.pressed = True
        elif self.pressed:
            self.released = True
        return action


def _alternatives(f, hit, base, end):
    """Try steering, braking and different lift times in a separate arena."""
    me = f.me
    t = hit.time
    x, y, z = hit.point
    steering = base.steer
    high = z > 148.
    dx, dy = x-me.pos[0], y-me.pos[1]
    ahead = dx*cos(me.yaw)+dy*sin(me.yaw)
    side = dy*cos(me.yaw)-dx*sin(me.yaw)
    turn = 1. if side > 0 else -1.
    if ahead < 0.:
        turn *= -1.
    # Generate the approach and the jump separately. A high ball to
    # either side can need braking or even a reverse before taking off.
    drives = (base, Controls(1., steering), Controls(1., 0., boost=True),
              Controls(1., turn, boost=True), Controls(1., -turn, boost=True),
              Controls(0.), Controls(-1.), Controls(-1., turn),
              Controls(1., turn), Controls(1., -turn), Controls(-1., -turn))
    if high and f.flip_available is not False:
        lead = round(max(.14, min(1.12, (z-83.)/485.))*120)
        takeoff = min(end-6, max(0, round(t*120)-lead))
        # Search a few takeoff times too. Coasting or braking before
        # takeoff can be essential to avoid flying under a rising cross.
        for n, drive in enumerate(dict.fromkeys(drives)):
            delay = takeoff if n < 4 else min(end-12, takeoff+10)
            steps = [(delay, drive)] if delay else []
            hold = min(24, max(4, lead-6))
            press = Controls(1., jump=True, boost=drive.boost)
            steps.extend(((hold, press), (3, Controls(1., boost=drive.boost))))
            if z > 240 and end-delay > hold+3:
                steps.append((5, press))
            remaining = end-sum(n for n, _ in steps)
            if remaining > 0:
                steps.append((remaining, Controls(1., boost=drive.boost)))
            yield tuple(steps)
    else:
        for drive in dict.fromkeys(drives):
            yield ((end, drive),)
    if f.flip_available is False or t > .49:
        return
    # A lateral or backward dodge can still block a shot too close to
    # reach by turning the car. Account for momentum at the collision.
    rx, ry = dx-me.vel[0]*t, dy-me.vel[1]*t
    scale = max(1., hypot(rx, ry))
    pitch = -(rx*cos(me.yaw)+ry*sin(me.yaw))/scale
    yaw = (ry*cos(me.yaw)-rx*sin(me.yaw))/scale
    for first in (3, 9):
        yield ((first, Controls(jump=True)), (3, Controls()),
               (max(3, end-first-3), Controls(jump=True, pitch=pitch, yaw=yaw)))


def _preview(f, path, hit, base):
    """Accept a save attempt only on a real simulated hit with a safe exit."""
    from match_touch import _field
    horizon = 1.35 if hit.point[2] > 240 else .95
    if hit.time > horizon or dist(f.me.pos, hit.point) > 2300*hit.time+195.:
        return None
    field = _field()
    field.prepare(f)
    ticks = round(120*min(path[-1][0], hit.time+.26))+8
    best, score = None, -1e6
    seen = set()
    # Short-range attempts are cheap. Leave room for both emergency
    # dodges even when all eleven steering candidates are distinct.
    limit = 13 if hit.time <= .49 else 10
    for steps in _alternatives(f, hit, base, ticks):
        if len(seen) >= limit:
            break
        if steps in seen:
            continue
        seen.add(steps)
        trial = field.sequence(steps, reject_goal=True)
        if not trial:
            continue
        tick, ball, vel, _, _ = trial
        d = f.me.direction
        if -ball[1]*d > 5215. or tick >= 120*path[-1][0]:
            continue
        if vel[1]*d < 0. and _path(ball, vel, field.arena.ball.get_state().ang_vel.as_tuple(), d):
            continue
        quality = vel[1]*d + .3*abs(vel[0]) - 4.*tick
        if quality > score:
            best = Dive(f.time, path, steps, tick)
            score = quality
            if quality > 900.:
                break
    return best


def block(f, path, adjustment):
    from match_execution import STEER, TIMING
    from match_flight import launch
    me = f.me
    if not me.grounded or me.pos[2] > 55 or abs(me.pitch)+abs(me.roll) > .35:
        return None
    _, _, hit = intercept(me, path)
    if hit.point[2] >= 360 and me.boost > 0:
        climb = launch(f, hit, hit.point, None)
        if climb is not None and climb.eta <= path[-1][0]:
            return climb
    timing = .025*adjustment[TIMING] if adjustment else 0.
    correction = .08*adjustment[STEER] if adjustment else 0.
    dx, dy, z = (a-b for a, b in zip(hit.point, me.pos))
    t = hit.time
    miss = hypot(dx-me.vel[0]*t, dy-me.vel[1]*t)
    up = min(.8, .095+max(0., z-120.)*.00186)+timing
    jump = (f.flip_available is not False and t > .025 and
            (z > 110 and t <= up and miss < 180.+650*t*t or
             t < .22 and 72 < miss < 280 and z < 200))
    base = Block(f.time, hit, correction)
    option = _preview(f, path, hit, base.command(f))
    if option is not None:
        return option
    base.launch = jump and z < 500 and miss < 160.+160*t*t
    return base
