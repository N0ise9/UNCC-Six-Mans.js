"""Pad routes for the match actor. Only pad timers visible at decision time are used."""
from math import cos, hypot, sin

import numpy as np

from match_anticipation import next_play
from match_guard import incoming
from match_policy import INDEX, goal_lane
from match_support import support_target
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


def _claimed(car, px, py, arrival):
    """A fast car can cross the pad and leave before our arrival."""
    if car.demolished:
        return False
    dx, dy = px-car.pos[0], py-car.pos[1]
    vx, vy, vz = car.vel
    t = min(arrival+.08, 1., max(0., (dx*vx+dy*vy)/max(1., vx*vx+vy*vy)))
    return (hypot(dx-t*vx, dy-t*vy) < 245. and
            car.pos[2]+t*(vz-325.*t) < 230.)


def _free_pickup(f, hit, facing, speed):
    """Keep a fast direct approach when it already crosses a usable pad."""
    if speed < 1050.:
        return False
    x, y = f.me.pos[:2]
    c, s = facing
    dx, dy = hit.point[0]-x, hit.point[1]-y
    along = dx*c+dy*s
    if abs(dy*c-dx*s) > .16*along or f.me.vel[0]*c+f.me.vel[1]*s < .96*speed:
        return False
    reach = min(along-400., 1.8*(speed+400.))
    for px, py, _, wait in f.pads:
        dx, dy = px-x, py-y
        if wait <= 0 and 0 < dx*c+dy*s < reach and abs(dy*c-dx*s) < 115.:
            return True
    return False


def quick_route(f, target, assignment=None, *, danger=False):
    """A live waypoint on the current drive, independent of the selected skill.

    Reconsider every motor step. Do not wait for respawns or lock a car onto
    a waypoint once a new touch, changed race or stolen pad invalidates it.
    """
    me = f.me
    if (danger or f.kickoff or f.touched or not f.pads or me.boost >= 20.
            or me.demolished or not me.grounded or me.pos[2] > 45.
            or abs(me.roll)+abs(me.pitch) > .2
            or assignment and (assignment.danger or assignment.yielding)):
        return None
    x, y = me.pos[:2]
    bx, by = f.ball[:2]
    d = me.direction
    if (hypot(bx-x, by-y) < 1000. or incoming(f) or goal_lane(f, 1-me.team)
            or d*by < -2000. or d*by < 0 and d*f.velocity[1] < -900.):
        return None
    support = assignment is not None and assignment.rank > 0
    hits = intercepts(f)
    hit = hits[me.id]
    rival = min((h.time for h in hits.values() if h.car.team != me.team), default=4.)
    if (hit.time < .95 or not support and (
            rival < 1.1 or hit.time < 1.65 and rival-hit.time < .24)):
        return None
    play = next_play(f)
    if play and play.team != me.team and play.shot:
        return None
    if target is None:
        if support:
            target = support_target(f, assignment.rank, assignment.leader, assignment.point)
        elif rival < hit.time-.22:
            return None  # A beaten first man may be turning back to defend.
        else:
            target = hit.point

    vx, vy = me.vel[:2]
    speed = hypot(vx, vy)
    gx, gy = target[0]-x, target[1]-y
    direct = hypot(gx, gy)
    # Leave room to brake into the actual support lane or turn for contact.
    reserve = 300.+speed*speed/7000. if support else 550.
    if direct < reserve+200.:
        return None
    c, s = cos(me.yaw), sin(me.yaw)
    if speed > 1050. and not support and _free_pickup(f, hit, (c, s), speed):
        return None
    # A support car already rotating home with a teammate winning the ball
    # can sweep a full tank. Require the car to be moving toward it already.
    rotating = (support and assignment.advantage > .1 and d*gy < -200.
                and d*by > 500. and d*f.velocity[1] > -350. and rival > 1. and speed > 650.)
    best, waypoint = float("inf"), None
    for px, py, big, wait in f.pads:
        if wait > 0.:
            continue
        dx, dy = px-x, py-y
        length = hypot(dx, dy)
        if not 125. < length < min(1750., direct-reserve):
            continue
        # A short first leg can still be a sharp turn or a dead end.
        along = (dx*gx+dy*gy)/direct
        sweep = big and rotating and d*dy < 0 and dx*vx+dy*vy > .9*speed*length
        if along < (.60 if sweep else .90)*length or dx*c+dy*s < .82*length:
            continue
        across = abs(dx*gy-dy*gx)/direct
        extra = length+hypot(gx-dx, gy-dy)-direct
        if across > (650. if sweep else 360.) or extra > (300. if sweep else 105.-2.*me.boost):
            continue
        # At speed, bound the lateral correction by time remaining. Don't
        # burn momentum trying to hook a pad we can no longer reach.
        if speed > 250. and ((dx*vx+dy*vy) < .82*speed*length or
                abs(dx*vy-dy*vx)/speed > 110.+850.*(length/speed)**2):
            continue
        pad = px, py, 0.
        if support and not safe_detour(f, pad, assignment):
            continue
        arrival = length/max(750., speed)+.06
        if any(_claimed(car, px, py, arrival) for car in f.others):
            continue
        cost = extra+.13*across+.025*length-120.*big
        if cost < best:
            best, waypoint = cost, pad
    return waypoint


def options(f, obs, plan, assignment):
    """Expose distinct large and small pickups on a run, rotation or retreat."""
    result = np.zeros(ROUTE_WIDTH, np.float32)
    me = f.me
    if f.kickoff or me.demolished:
        return result
    for index, key in enumerate(("small_pads", "boost", "boost_steal"), 29):
        obs.bias[INDEX[key]] = -1e4
        plan.destinations.pop(key, None)
        plan.features[index] = -1.
    if (not f.pads or f.touched or not me.grounded or me.pos[2] > 70 or me.boost >= 55 or obs.danger
            or (assignment and (assignment.yielding or assignment.danger))):
        return result
    play = next_play(f)
    if play and play.team != me.team and play.shot:
        return result
    x, y, _ = me.pos
    d = me.direction
    bx, by, _ = f.ball
    gap = hypot(bx-x, by-y)
    hit = intercepts(f)[me.id]
    support = assignment is not None and assignment.rank > 0
    if gap < 900 or hit.time < .90 or (not support and abs(obs.race) < .22 and hit.time < 1.6):
        return result
    # When beaten, plan back toward the threatened lane. The opponent
    # will probably change the ball trajectory before we get there.
    behind = obs.race < -.22
    if support:
        # Use the same lane as the off-ball motor. A pad near a generic
        # back-post estimate can actually pull us out of a good position.
        gx, gy, _ = support_target(f, assignment.rank, assignment.leader, assignment.point)
        if hypot(gx-x, gy-y) < 275.+(me.vel[0]**2+me.vel[1]**2)/7000.:
            return result
        if assignment.rank == 1 and assignment.advantage > .15 and hypot(gx-x, gy-y) < 1800.:
            rx, ry, _ = support_target(f, 1, assignment.leader, assignment.point, receiving=True, outlet=True)
            if hypot(rx-x, ry-y) < 275.:
                return result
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
    # A long trip can tie at the three-second prediction horizon. That is
    # not an immediate 50/50. Permit a short, nearly free pickup on the way.
    need = min(1., max(0., (24.-me.boost)/16.))
    room = (not defense and (support or hit.time > 1.6 and hit.time+obs.race > 1.25)
            and not (need and not support and _free_pickup(f, hit, facing, speed)))
    best = {}
    for px, py, big, wait in f.pads:
        dx, dy = px-x, py-y
        distance = hypot(dx, dy)
        if not 125 < distance < (2800 if big else 1750) or wait > distance/2300.:
            continue
        if not big and me.boost > 36:
            continue
        alignment = (dx*facing[0]+dy*facing[1])/distance
        # Value a refill on rotation against time before the next threat.
        # A route to a side tank can add distance to an arbitrary support
        # waypoint yet still leave ample time to get goal-side.
        refill = (big and support and wait <= 0. and me.boost < 37. and not defense
                  and d*by > -500. and d*f.velocity[1] > -740.
                  and (covered or (assignment.advantage > -.12 and d*by > 850.
                                   and d*(by-py) > 1100.))
                  and distance < (2450. if covered else 1850.)
                  and alignment > (.48 if speed > 1120. else -.15))
        if not refill and alignment < (.6 if speed > 1200 else .15):
            continue
        extra = distance+hypot(gx-px, gy-py)-direct
        turn = (1.-alignment)*(.2+speed/7000.)
        cost = extra/1600.+turn
        budget = (.72 if big else .26) if support or behind else min(.42, obs.race*.7)
        on_route = (need and room and wait <= 0 and distance < direct-300. and alignment > .68
                    and (dx*(gx-x)+dy*(gy-y)) > .7*distance*direct
                    and dx*me.vel[0]+dy*me.vel[1] >= 0.)
        if on_route:
            budget = max(budget, .18*need)
        # A car already rotating at speed can take the corner or midfield
        # tank without losing a second turn back toward open space.
        sweep = big and alignment > .72 and distance < 1700 and me.boost < 30.
        if sweep and (covered or ((support or behind) and (py-y)*d < -260)):
            budget = 1.4 if covered else .95
        if refill:
            budget = max(budget, 2.05 if covered else 1.32)
        if defense:
            budget = min(.18, budget)
        if cost > budget or (defense and (py-y)*d > 150):
            continue
        pad = (px, py, 0.)
        if support and not safe_detour(f, pad, assignment, covered=covered):
            continue
        # Yield to a car already sweeping through this pad.
        arrival = distance/max(1100., speed)+turn
        if any(_claimed(c, px, py, arrival) for c in f.others):
            continue
        score = (1.6 if big else .58) + (36.-me.boost)/55. - cost - distance/4000.
        if on_route:
            score += 1.4*need*max(0., 1.-cost/.24)
        if sweep:
            score += .65
        if refill:
            score += 1.35+.45*cost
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
