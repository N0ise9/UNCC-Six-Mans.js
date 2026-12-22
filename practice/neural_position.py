"""Causal team roles and car-relative routes for the neural controller."""
from math import atan2, cos, hypot, sin

from neural_coordination import owns_ball, support_lane
from neural_intercept import HORIZON, intercepts
from neural_pressure import protection
from policy import arrival


def priority(frame, car, hit):
    """Match the training team's challenger choice using visible cars only."""
    eta = hit.time if hit.time < HORIZON else HORIZON + arrival(car, frame)
    # Only the touching seat sees its own contact flag. Base the rotation
    # on shared motion so two seats cannot both call themselves first.
    carrying = hypot(*frame.velocity[:2]) > 150 and owns_ball(frame, car)
    return not carrying, eta, car.id


def position_role(frame, race):
    me = frame.me
    teammates = [hit for hit in race.values() if hit.car.team == me.team]
    first = min(teammates, key=lambda hit: priority(frame, hit.car, hit))
    if first.car.id == me.id:
        return "first"
    last = min((hit.car for hit in teammates if hit is not first),
               key=lambda c: (c.pos[1]*me.direction, c.id))
    return "last" if last.id == me.id else "second"


def _clip(x):
    return max(-1., min(1., x))


def positioning(frame, pads, *, routes=False):
    """Compare the intercept, off-ball assignment and costs of two boost detours.

    Every direction uses the car's own nose. A turn that is already in
    progress can warrant centering the wheel before the nose lines up.
    No lane, target or action supplied by a drill enters the observation.
    """
    me = frame.me
    if me.demolished or frame.kickoff:
        return (0.,)*32
    x, y, _ = me.pos
    d = me.direction
    race = intercepts(frame)
    own = race[me.id]
    role = position_role(frame, race)
    mate = rival = HORIZON
    behind = 0
    for hit in race.values():
        if hit.car.team != me.team:
            rival = min(rival, hit.time)
        elif hit.car.id != me.id:
            mate = min(mate, hit.time)
            behind += int((frame.ball[1]-hit.car.pos[1])*d > 0)
    result = [role == "first", role == "second", role == "last",
              _clip(rival-own.time), _clip(mate-own.time), behind/2,
              _clip((frame.ball[1]-y)*d/1500), _clip((own.point[1]-y)*d/1500)]
    c, s = cos(me.yaw), sin(me.yaw)

    def route(point):
        dx, dy = point[0]-x, point[1]-y
        gap = max(1., hypot(dx, dy))
        forward, lateral = (dx*c+dy*s)/gap, (dy*c-dx*s)/gap
        turn = atan2(0. if abs(lateral) < 1e-8 else lateral, forward) - .095*me.angular[2]
        closing = (me.vel[0]*dx + me.vel[1]*dy)/gap
        return forward, lateral, _clip(turn*5), min(1., gap/3200), _clip(closing/2300)

    result.extend(route(own.point))
    result.append(_clip((own.point[2]-me.pos[2])/1000))
    lane = None if role == "second" or owns_ball(frame) else protection(frame, role)
    guarding = lane is not None
    if lane is None and role != "first":
        lane = support_lane(frame, role)
    result.extend(route(lane) if lane else (0.,)*5)
    result.append(guarding)
    end = lane or own.point
    direct = hypot(end[0]-x, end[1]-y)
    choice = None
    if routes:
        # The experimental policy still gets the nearest two pads in the
        # base observation. These slots describe options along its route.
        from neural_routes import plan, route_pads
        pads = route_pads(frame, end)
        choice = plan(frame, role, end, guarding=guarding, pads=pads)
    for pad in pads:
        if pad is None:
            result.extend((0.,)*6)
            continue
        via = hypot(pad[0]-x, pad[1]-y) + hypot(end[0]-pad[0], end[1]-pad[1])
        result.extend(route(pad)[:4])
        # A signed flag distinguishes the viable detour from an ordinary
        # available pad. Only experimental checkpoints use negative values.
        chosen = choice is not None and choice.pad == pad
        result.extend((_clip((via-direct)/1100), -1. if chosen else pad[3] <= 0))
    return result
