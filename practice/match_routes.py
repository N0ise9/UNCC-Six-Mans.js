"""Pad routes for the match actor. Only pad timers visible at decision time are used."""
from math import cos, hypot, sin

import numpy as np

from match_policy import INDEX
from neural_intercept import intercepts


ROUTE_WIDTH = 12


def safe_detour(f, pad, assignment, *, covered=False):
    """A supporting boost route must not cut through the first player's lane."""
    x, y, _ = f.me.pos
    vx, vy = pad[0]-x, pad[1]-y
    length2 = max(1., vx*vx+vy*vy)
    for bx, by, _ in (f.ball, assignment.point):
        t = max(0., min(1., ((bx-x)*vx+(by-y)*vy)/length2))
        if hypot(x+t*vx-bx, y+t*vy-by) < 800.:
            return False
    return covered or (pad[1]-assignment.point[1])*f.me.direction < -300.


def options(f, obs, plan, assignment):
    """Expose distinct large and small pickups on a run, rotation or retreat."""
    result = np.zeros(ROUTE_WIDTH, np.float32)
    me = f.me
    if f.kickoff or me.demolished or not f.pads:
        return result
    for index, key in enumerate(("small_pads", "boost", "boost_steal"), 29):
        obs.bias[INDEX[key]] = -1e4
        plan.destinations.pop(key, None)
        plan.features[index] = -1.
    if (not me.grounded or me.pos[2] > 70 or me.boost >= 55 or obs.danger
            or (assignment and assignment.yielding)):
        return result
    x, y, _ = me.pos
    d = me.direction
    bx, by, _ = f.ball
    gap = hypot(bx-x, by-y)
    hit = intercepts(f)[me.id]
    support = assignment is not None and assignment.rank > 0
    if gap < 900 or (not support and (hit.time < .90 or abs(obs.race) < .22 and hit.time < 1.6)):
        return result
    # When beaten, plan back toward the threatened lane. The opponent
    # will probably change the ball trajectory before we get there.
    behind = obs.race < -.22
    if support:
        px, py, _ = assignment.point
        gx = .35*px
        gy = max(-4450., min(2150., d*py-(2400. if assignment.rank==2 else 1500.)))*d
    elif behind:
        gx, gy = .45*bx, d*max(-4580., d*by-2150.)
    else:
        gx, gy = hit.point[:2]
    direct = hypot(gx-x, gy-y)
    defense = d*by < -2000 or (d*by < 0 and d*f.velocity[1] < -900)
    if defense and d*y < -3500 and abs(x) < 1600:
        return result
    covered = (support and assignment.rank == 1 and not defense and
               any(c.team == me.team and c.id != assignment.leader and not c.demolished
                   and (c.pos[1]-by+.35*c.vel[1])*d < -600. and abs(c.pos[0]) < 2600.
                   for c in f.others))
    speed = hypot(*me.vel[:2])
    facing = cos(me.yaw), sin(me.yaw)
    best = {}
    for px, py, big, wait in f.pads:
        dx, dy = px-x, py-y
        distance = hypot(dx, dy)
        if not 125 < distance < (2800 if big else 1750) or wait > distance/2300.:
            continue
        if not big and me.boost > 36:
            continue
        alignment = (dx*facing[0]+dy*facing[1])/distance
        if alignment < (.6 if speed > 1200 else .15):
            continue
        extra = distance+hypot(gx-px, gy-py)-direct
        turn = (1.-alignment)*(.2+speed/7000.)
        cost = extra/1600.+turn
        budget = (.72 if big else .26) if support or behind else min(.42, obs.race*.7)
        # A car already rotating at speed can take the corner or midfield
        # tank without losing a second turn back toward open space.
        sweep = big and alignment > .72 and distance < 1700 and me.boost < 30.
        if sweep and (covered or ((support or behind) and (py-y)*d < -260)):
            budget = 1.4 if covered else .95
        if defense:
            budget = min(.18, budget)
        if cost > budget or (defense and (py-y)*d > 150):
            continue
        pad = (px, py, 0.)
        if support and not safe_detour(f, pad, assignment, covered=covered):
            continue
        # Yield to a car already sweeping through this pad.
        arrival = distance/max(1100., speed)+turn
        if any(not c.demolished and hypot(c.pos[0]+t*c.vel[0]-px, c.pos[1]+t*c.vel[1]-py) < 245
               for c in f.others for t in (min(arrival, .55),)):
            continue
        score = (1.6 if big else .58) + (36.-me.boost)/55. - cost - distance/4000.
        if sweep:
            score += .65
        if big not in best or score > best[big][0]:
            best[big] = score, pad, alignment, cost, distance
    for big, (score, pad, alignment, cost, distance) in best.items():
        offset = 6 if big else 0
        result[offset:offset+6] = (1., d*(pad[0]-x)/2800., d*(pad[1]-y)/2800.,
                                  alignment, cost, distance/2800.)
        key = "boost" if big else "small_pads"
        plan.destinations[key] = pad
        plan.features[29+int(big)] = max(-1., min(1., score))
        plan.bias[INDEX[key]] = 0.
        obs.bias[INDEX[key]] = 1.+(2.4 if big else 1.75)*score
        if big and d*pad[1] > 0 and not defense:
            plan.destinations["boost_steal"] = pad
            plan.features[31] = plan.features[30]
            obs.bias[INDEX["boost_steal"]] = .4+score
            plan.bias[INDEX["boost_steal"]] = 0.
    return result
