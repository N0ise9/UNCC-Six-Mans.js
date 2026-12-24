"""Forecast a grounded interception and its outgoing clearance in isolation."""
from dataclasses import dataclass
from math import atan2, degrees, hypot, sqrt

import numpy as np

from academy_finishing import _inputs, _reset
from arena import Controls


HOLD = 32
OUTLETS = ("defense", "save", "low_boost_save")


def approach(frame):
    """Estimate the crossing relative to the defender, on either team."""
    car, d = frame.me, frame.me.direction
    gap = d*(frame.ball[1]-car.pos[1])-140.
    closing = d*(car.vel[1]-frame.velocity[1])
    t = 2.*gap / (closing+sqrt(closing**2 + 3600.*gap))
    lead = frame.ball[0]+t*frame.velocity[0]
    side = 1 if car.pos[0] > lead else -1
    run = t*(d*car.vel[1]+900.*t)
    return side, t, lead, abs(car.pos[0]-lead)/run


@dataclass(frozen=True, slots=True)
class Cut:
    steer: float
    switch: int
    exit: float
    skill: str = "defense"
    launch: int = HOLD

    def command(self, tick):
        return Controls(throttle=1., steer=self.steer if tick < self.switch else self.exit,
                        boost=self.skill != "low_boost_save", jump=tick >= self.launch and tick < HOLD)


def _forecast(frame, side, line):
    """Use the side immediately before contact. A cross can pass midfield X en route."""
    arena, car = _reset(frame)
    d = frame.me.direction
    car.set_controls(_inputs(line.command(0)))
    b, c = arena.ball.get_state(), car.get_state()
    for tick in range(HOLD):
        if tick in (line.switch, line.launch):
            car.set_controls(_inputs(line.command(tick)))
        wing = 1 if b.pos.x > 0 else -1
        car_before, ball_before = c, b
        arena.step(8)
        c, b = car.get_state(), arena.ball.get_state()
        if c.ball_hit_info.is_valid:
            forward = b.vel.y*d
            angle = degrees(atan2(side*b.vel.x, forward)) - side*wing*45.
            active = abs(line.steer) > .25 or (tick > line.switch and abs(line.exit) > .25)
            valid = active and abs(c.pos.x-frame.me.pos[0]) > 130. and forward > 350.
            if line.skill != "defense":
                # Verify the approach before impact. Even a sideways skid
                # can produce a correctly angled rebound on the next tick.
                f = car_before.rot_mat.forward
                dx = ball_before.pos.x-car_before.pos.x
                dy = ball_before.pos.y-car_before.pos.y
                valid &= abs(f.x*dx+f.y*dy) > .41*hypot(dx, dy)
                if line.skill == "save":
                    v = car_before.vel
                    valid &= abs(f.x*v.x+f.y*v.y) > .71*hypot(v.x, v.y)
                else:
                    valid &= forward > 400.
            if abs(angle) < 150.:
                return angle, valid
            break
        if d*(b.pos.y-c.pos.y) < -180.:
            break
    # Distinguish running past the inside shoulder from falling short.
    return (180. if side*(c.pos.x-b.pos.x) < 0 else -180.), False


def aim(frame, side, profiles, skill="defense", *, refine=False):
    """Refine the analog approach. Change turn timing across contact discontinuities."""
    best, choice = float("inf"), None
    sign = side*frame.me.direction
    for switch, exit_turn, estimate, launch in profiles:
        lo, hi = -.25, 1.
        turn = max(0., min(.98, estimate))
        prev = None
        for _ in range(16 if refine else 12):
            # The controller stores (steer + 1) in float32. A one-bit
            # difference can put a grazing collision on a different tick.
            line = Cut(float(np.float32(1.+sign*turn))-1., switch, float(np.float32(1.+sign*exit_turn))-1.,
                       skill, launch)
            error, valid = _forecast(frame, side, line)
            if valid and abs(error) < best:
                best, choice = abs(error), line
                if best < (.015 if refine else .55):
                    return choice
            if error > 0:
                hi = turn
            else:
                lo = turn
            # Interpolate only between hits on the same local slope.
            guess = (lo+hi)*.5
            if abs(error) < 60.:
                if prev and abs(turn-prev[0]) > 1.e-5:
                    slope = (error-prev[1])/(turn-prev[0])
                    if 50. < slope < 3500. and lo < turn-error/slope < hi:
                        guess = turn-error/slope
                prev = turn, error
            turn = guess
        if best < (.10 if refine else 1.45):
            break
    return choice


def demonstrate(frame, variant, skill="defense"):
    side, t, _, fraction = approach(frame)
    # Keep a steady arc where possible. Cut back toward the flank for a
    # square impact, or let the wheels straighten to meet the shot later.
    turns = [(HOLD, 0.), (7, -1.), (8, -1.), (6, 0.), (5, -.65), (9, -1.),
             (10, 0.), (4, -.5), (6, -1.), (8, 0.), (7, 0.), (10, -1.)]
    first = variant % len(turns)
    launches = [HOLD]
    if skill == "save" and frame.velocity[2] > 235.:
        # High shots can cross above the bumper. Try a short hop at
        # different times relative to the estimated arrival of the ball.
        launches += [round(15*t)-i for i in (1, 2, 0, 3, 4, 5, 6)]
        if frame.ball[2]+t*(frame.velocity[2]-325.*t) > 170.:
            launches.append(launches.pop(0))
    profiles = ((n, u, fraction, launch) for launch in launches for n, u in turns[first:]+turns[:first])
    return aim(frame, side, profiles, skill, refine=bool(variant))
