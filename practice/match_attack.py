"""First-car decisions using only current trajectories and visible rivals."""
from math import cos, hypot, sin

from match_plans import _SHOT, _CARRY
from match_policy import INDEX
from neural_intercept import HORIZON, intercepts


RUN = ("speed", "car_control", "pathing", "trajectory", "pacing")
STRIKE = ("power_shot", "ground", "placement", "direction", "flip_shot")


def initiative(f):
    """Keep the existing 3v3 motor. All modes still learn the lane projection."""
    return len(f.others) < 5


def diagonal(frame, hit, lead):
    """Only commit to a travel dodge with runway and room to land."""
    me = frame.me
    if (not me.grounded or frame.flip_available is False or me.pos[2] > 45
            or not .98 < hit.time < HORIZON or lead < .12 or abs(me.angular[2]) > .75):
        return 0.
    dx, dy = hit.point[0]-me.pos[0], hit.point[1]-me.pos[1]
    c, s = cos(me.yaw), sin(me.yaw)
    ahead, side = dx*c+dy*s, dy*c-dx*s
    if (ahead > 2150 and .10*ahead < abs(side) < .28*ahead and
            850 < me.vel[0]*c+me.vel[1]*s < 1750 and
            abs(me.pos[0]+c*1800) < 3550 and abs(me.pos[1]+s*1800) < 4500):
        return .65 if side > 0 else -.65
    return 0.


def prepare(f, obs, plan, *, triples=False):
    """Filter unreachable attacks before sampling. Return the next decision interval."""
    if f.kickoff or obs.role or obs.danger or not f.me.grounded:
        return 5
    me = f.me
    hit = intercepts(f)[me.id]
    x, y, z = hit.point
    race = obs.race
    if not triples and not diagonal(f, hit, race):
        obs.bias[INDEX["diagonal_flip"]] = -1e4
    # A shot at the unattended projection is impossible if the ball will
    # already have been played. Keep a short margin for contested touches.
    beaten = race < -.24 and hit.time > .32
    if beaten or hit.time >= HORIZON:
        for key in (*_SHOT, *_CARRY, "pass_play"):
            obs.bias[INDEX[key]] = -1e4
        return 2 if hit.time+race < .70 else 4
    gap = hypot(x-me.pos[0], y-me.pos[1])
    # Allow a setup on a low, arriving cross even while it is still high
    # or far away. A touch from behind the play must not be a blind shot.
    if (z < 180 and hit.time < 1.45 and abs(x) < 3500 and y*me.direction > -1450
            and (y-me.pos[1])*me.direction > -.10*gap and race >= -.08):
        aim = plan.target("ground")
        if aim is not None and (not triples or plan.features[1] > 0):
            for key in STRIKE:
                i = INDEX[key]
                if obs.bias[i] < -100:
                    obs.bias[i] = 1. if key in ("ground", "power_shot") else .2
                    plan.bias[i] = .7*max(-1., min(1., plan.features[0]+.3*plan.features[26]))
            # A threatening open shot is different from a defender
            # already sitting in the lane. Keep possession or pass then.
            if not triples and plan.features[1] < -.55 and race > .45 and gap < 1650:
                for key in STRIKE:
                    obs.bias[INDEX[key]] -= .7
                obs.bias[INDEX["control"]] = max(2., obs.bias[INDEX["control"]])
                if plan.target("pass_play") is not None:
                    obs.bias[INDEX["pass_play"]] = max(2., obs.bias[INDEX["pass_play"]])
    return 2 if min(hit.time, hit.time+race) < .65 else 4


def opportunity(f, assignment):
    """Recognize a change in a first car's reachable play between decisions."""
    if (f.kickoff or not f.me.grounded or f.me.pos[2] > 55 or f.me.demolished
            or assignment is not None and assignment.rank):
        return None
    hits = intercepts(f)
    hit = hits[f.me.id]
    if hit.time > 1.45:
        return None
    rival = min((h.time for h in hits.values() if h.car.team != f.me.team), default=HORIZON)
    lead = rival-hit.time
    if lead < -.24 and hit.time > .32:
        return "beaten"
    x, y, z = hit.point
    if 295 < z < 1500 and hit.time < 1.15 and f.me.boost > 14:
        return "lift"
    if z < 180 and lead >= -.08 and y*f.me.direction > -1450 and abs(x) < 3500:
        return "low"
    return None


def _block(f, rival):
    """Meet the likely return goal-side of a rival's imminent touch."""
    me = f.me
    x, y, z = rival.point
    car = rival.car
    # Blend their run through the ball and the direction of our net.
    gx, gy = -x, -5120.*me.direction-y
    net = max(1., hypot(gx, gy))
    dx, dy = x-car.pos[0], y-car.pos[1]
    if hypot(dx, dy) < 150:
        dx, dy = car.vel[:2]
    length = max(1., hypot(dx, dy))
    ux, uy = .65*gx/net+.35*dx/length, .65*gy/net+.35*dy/length
    gap = hypot(x-me.pos[0], y-me.pos[1])
    setback = min(1050., .6*net, max(210., .43*gap-660.*rival.time))
    scale = setback/max(.25, hypot(ux, uy))
    return (max(-3500., min(3500., x+ux*scale)),
            max(-4740., min(4740., y+uy*scale)), 17.)


def contact(f, hit, destination, lead):
    """Aim the nose behind the desired impulse, accounting for lateral drift."""
    x, y, z = hit.point
    me = f.me
    vx, vy, vz = f.velocity
    dx, dy = f.ball[0]-me.pos[0], f.ball[1]-me.pos[1]
    gap = max(1., hypot(dx, dy))
    closing = ((me.vel[0]-vx)*dx+(me.vel[1]-vy)*dy)/gap
    # Interpolate inside a forecast step when closing quickly. Use the
    # forecast itself through bounces, and for balls crossing at a sharp angle.
    t = max(0., gap-145.)/max(1., closing)
    if (t < .32 and gap < 800 and closing > 350 and abs(t-hit.time) < .11 and
            abs(vz) < 280 and abs(f.ball[0]) < 3580 and abs(f.ball[1]) < 4800):
        x, y = f.ball[0]+vx*t, f.ball[1]+vy*t
    # Avoid grazing the outside of the post at a tight angle. Keep a
    # larger margin when the ball has substantial sideways momentum.
    gx, gy = destination[:2]
    if gy == me.direction*5120.:
        gx *= max(.45, 1.-abs(hit.velocity[0])/2400.)
    dx, dy = gx-x, gy-y
    distance = max(1., hypot(dx, dy))
    dx, dy = dx/distance, dy/distance
    cross = (dx*hit.velocity[1]-dy*hit.velocity[0])
    correction = max(-.62, min(.62, .65*cross/max(1250., hypot(*me.vel)+600.)))
    nx, ny = dx+dy*correction, dy-dx*correction
    # Line up early with time to turn. Do not drive a wide arc in a 50/50.
    room = min(1., max(0., (lead+.05)/.55))
    behind = 60.+room*min(240., 40.+max(0., gap-400.)*.14)
    s = behind/max(1., hypot(nx, ny))
    return x-nx*s, y-ny*s, z


def fuel(f, target):
    """Use a ready pad along a long run, never turn back or abandon a close race."""
    me = f.me
    x, y, _ = me.pos
    dx, dy = target[0]-x, target[1]-y
    gap = hypot(dx, dy)
    if me.boost >= 32 or gap < 1650 or abs(x) > 3700 or abs(y) > 4800:
        return None
    best = 0.
    goal = None
    for px, py, big, wait in f.pads:
        rx, ry = px-x, py-y
        along = (dx*rx+dy*ry)/gap
        if not 200 < along < min(gap-600, 2450.) or wait > along/2300.:
            continue
        lateral = abs(dx*ry-dy*rx)/gap
        if lateral > min(540. if big else 330., 80.+.27*along):
            continue
        if (rx*me.vel[0]+ry*me.vel[1]) < -150.*along:
            continue
        if along < 600 and lateral < 90.:
            continue
        extra = hypot(rx, ry)+hypot(dx-rx, dy-ry)-gap
        score = (200. if big else 110.)-extra-.03*along
        if score > best:
            best, goal = score, (px, py, 17.)
    return goal


def route(f, key, destination):
    """Refresh the first player's approach between tactical decisions."""
    me = f.me
    if (f.kickoff or not me.grounded or me.pos[2] > 55 or
            key not in (*RUN, *STRIKE, "pass_play", "defense", "fake_challenge", "reaction")):
        return None
    hits = intercepts(f)
    hit = hits[me.id]
    rival = min((h for h in hits.values() if h.car.team != me.team),
                key=lambda h: h.time, default=None)
    lead = (rival.time if rival else HORIZON)-hit.time
    if rival and lead < -.24 and hit.time > .32:
        # The network can choose between covering a likely return and
        # closing down the player. A speed or car-control decision still
        # goes through the intercept, especially useful with a teammate back.
        if (rival.time < .8 and rival.point[2] < 550 and
                key in ("defense", "fake_challenge", "trajectory", "reaction")):
            target = _block(f, rival)
            return fuel(f, target) or target
        if key in ("pathing", "pacing"):
            return fuel(f, hit.point)
    if key in RUN and lead > .25 and hit.time > 1.1:
        pad = fuel(f, hit.point)
        if pad is not None:
            return pad
    if (key in ("defense", "fake_challenge", "reaction") or lead < -.1 or hit.time > 1.6
            or hit.point[2] > 190 or abs(hit.point[0]) > 3600):
        return None
    if key in RUN:
        if lead < .18 or (hit.point[1]-me.pos[1])*me.direction <= 0:
            return None
        destination = (0., 5120.*me.direction, 155.)
    if destination is not None:
        return contact(f, hit, destination, lead)


def dodge_time(f, timing):
    """Press jump so the dodge at tick 22 coincides with a low running hit."""
    me = f.me
    dx, dy = f.ball[0]-me.pos[0], f.ball[1]-me.pos[1]
    gap = max(1., hypot(dx, dy))
    vx, vy, vz = (a-b for a, b in zip(me.vel, f.velocity))
    closing = (vx*dx+vy*dy)/gap
    if closing < 500 or f.flip_available is False:
        return False
    t = (gap-145.)/closing
    target = 22/120.+.04*timing
    return (target-.024 < t < target+.052 and f.ball[2]-vz*t-325*t*t < 185.
            and abs(dx*vy-dy*vx)*t/gap < 90.)
