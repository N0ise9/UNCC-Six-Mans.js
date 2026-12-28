"""Compare the next race and shooting angle after a simulated attacking touch."""
from dataclasses import dataclass, replace
from math import atan2, cos, dist, hypot, sin

from arena import Frame
from match_plans import finish_window
from neural_intercept import HORIZON, intercepts


def project(car, seconds):
    """Short inertial estimate, including an observed turn, never future controls."""
    x, y, z = car.pos
    vx, vy, vz = car.vel
    turn = max(-.65, min(.65, car.angular[2]*min(.24, seconds)))
    if not car.grounded:
        z += seconds*(vz-325.*seconds)
        vz -= 650.*seconds
        if z < 17.:
            z, vz = 17., 0.
    c, s = cos(turn), sin(turn)
    ux, uy = vx*c-vy*s, vy*c+vx*s
    return replace(car, pos=(x+.5*(vx+ux)*seconds, y+.5*(vy+uy)*seconds, z),
                   vel=(ux, uy, vz), yaw=car.yaw+turn, grounded=car.grounded or z <= 17.)


@dataclass(frozen=True, slots=True)
class Continuation:
    receiver: int | None
    margin: float
    opening: float
    finish: bool
    score: float


def after_touch(f, trial, state, path, others):
    """Restart the race from the actual post-impact car and ball in the test arena."""
    _, ball, velocity, pos, speed = trial
    nose = state.rot_mat.forward
    car = replace(f.me, pos=pos, vel=speed, yaw=atan2(nose.y, nose.x),
                  boost=state.boost, grounded=state.is_on_ground)
    hits = intercepts(Frame(0., car, others, ball, velocity))
    us = car.team
    d = car.direction
    rival = min((h.time for h in hits.values() if h.car.team != us), default=HORIZON)
    # A strike which beats the nearest block is preferable to another setup.
    if path:
        margin = rival-path[-1][0]
        if margin >= .03:
            return Continuation(None, margin, 1., True, 3.+min(1., margin))

    # Do not count the bumper still in contact or a car underneath a rising
    # ball as a second play. A close dribble can still earn ordinary control.
    best = min((h for h in hits.values() if h.car.team == us
                and (h.car.id != car.id or dist(pos, ball) > 155.)),
               key=lambda h: (h.time, h.car.id), default=None)
    if not best or best.time > 1.55 or d*best.point[1] > 5080.:
        return Continuation(None, -1., -1., False, -1.7 if rival < 1.1 else 0.)
    margin = rival-best.time
    if margin < .06:
        return Continuation(None, margin, -1., False, max(-2., 3.*margin))

    x, y, z = best.point
    rx, ry = x-best.car.pos[0], y-best.car.pos[1]
    alignment = (d*ry*(5120.-d*y)-rx*x)/max(1., hypot(rx, ry)*hypot(x, 5120.-d*y))
    # A player forced to turn back toward midfield cannot strike on arrival.
    if alignment < -.25 or z > 810.:
        return Continuation(None, margin, -1., False, -.35)
    defenders = [(c, cos(c.yaw), sin(c.yaw)) for c in others if c.team != us]
    opening = finish_window(defenders, best.point, best.time, d)
    progress = max(-1., min(1., d*(y-f.ball[1])/1000.))
    quality = (1.2 + min(1., margin*2.) + .65*progress + .65*alignment
               + 1.4*opening - .5*best.time)
    return Continuation(best.car.id, margin, opening, False, quality)
