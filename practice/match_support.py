"""Off-ball routes for the match learner. All distances use game units."""
from math import cos, hypot, sin

from arena import Controls
from match_anticipation import shade
from neural_coordination import clear_lane
from neural_intercept import intercepts


def settle_support(frame, target, action, *, danger=False):
    """Brake into a useful support area, then wait without chasing tiny target changes.

    Only the off-ball motor calls this, after steering and pedal corrections.
    No latch survives a handoff, a new destination or a change of play.
    """
    me = frame.me
    if (danger or frame.kickoff or frame.touched or action.jump or not me.grounded
            or me.demolished or me.pos[2] > 40. or abs(me.pitch)+abs(me.roll) > .2):
        return action
    x, y = me.pos[:2]
    vx, vy = me.vel[:2]
    dx, dy = target[0]-x, target[1]-y
    gap = hypot(dx, dy)
    # Cover the post more tightly than an open midfield passing lane.
    radius = 90. if y*me.direction < -4000. else 150.
    if gap > radius:
        speed = hypot(vx, vy)
        # Full counter-throttle decelerates at ~3500 uu/s². Start a few
        # ticks early, aiming to stop inside the area, not on its boundary.
        stopping = speed*speed/7000. + .025*speed
        if gap > stopping+radius or speed < 25.:
            return action
        along = (dx*vx+dy*vy)/speed
        across = abs(dx*vy-dy*vx)/speed
        if along <= 0. or across > radius or along > stopping+.5*(radius-across):
            return action

    # Leave the motor free to receive a pass, avoid a bump or take over
    # immediately when the remaining teammate is demolished.
    def incoming(pos, vel, reach):
        rx, ry = pos[0]-x, pos[1]-y
        ux, uy = vel[:2]
        t = min(.45, max(0., -(rx*ux+ry*uy)/max(1., ux*ux+uy*uy)))
        return (hypot(rx+t*ux, ry+t*uy) < reach
                and pos[2]+t*(vel[2]-325.*t) < 260.)

    if incoming(frame.ball, frame.velocity, 340.):
        return action
    mate = False
    for car in frame.others:
        if not car.demolished:
            mate |= car.team == me.team
            if incoming(car.pos, car.vel, 235.):
                return action
    if not mate:
        return action
    forward = vx*cos(me.yaw)+vy*sin(me.yaw)
    # Re-evaluate at 120 Hz and release before braking becomes reverse.
    return Controls(throttle=-1. if forward > 25. else 1. if forward < -25. else 0.)


def _bounded(x, y):
    # Keep a car's turning room inside the corner ramps and off the posts.
    y = min(3980., max(-4750., y))
    width = min(3600., 7740.-abs(y))
    return min(width, max(-width, x)), y


def _exit(me, lane, obstacles, yielding, guard):
    """Turn wide when a direct run back would cut across the challenge."""
    d = me.direction
    x, y = d*me.pos[0], d*me.pos[1]
    dx, dy = lane[0]-x, lane[1]-y
    length = max(1., hypot(dx, dy))
    vx, vy = d*me.vel[0], d*me.vel[1]
    # A high-speed car needs to begin its turn further from the collision.
    speed = hypot(vx, vy)
    turn = min(400., .18*speed)
    for ox, oy in obstacles:
        rx, ry = ox-x, oy-y
        # A car giving up the race may still be barreling directly at
        # the ball even though its new target is behind it.
        if (yielding and speed > 400. and 0 < rx*vx+ry*vy < speed*(660.+turn*2.)
                and abs(rx*vy-ry*vx) < (390.+turn*.5)*speed):
            fx, fy = vx/speed, vy/speed
            lead = 0.
            preference = (dy*fx-dx*fy)/length*120.
        else:
            ahead = (rx*dx+ry*dy)/length
            if ahead < 0 or ahead > length or ahead > 1750.+turn:
                continue
            if abs(rx*dy-ry*dx) > (500.+turn*.4)*length:
                continue
            fx, fy = dx/length, dy/length
            lead = ahead*.38
            preference = (vy*fx-vx*fy)*.22
        # Route perpendicular to the line of travel. Prefer the side the
        # car is already on and favor preserving momentum after an abort.
        nx, ny = -fy, fx
        facing = 95.*d*(cos(me.yaw)*nx+sin(me.yaw)*ny)
        side = 1 if preference+facing-rx*nx-ry*ny >= -1e-6 else -1
        reach = 910.+turn
        for sign in (side, -side):
            tx, ty = _bounded(x+nx*sign*reach+fx*lead, y+ny*sign*reach+fy*lead)
            if not guard and abs(tx) < 1050. and ty < -3540.:
                # Leave the goal mouth to the covering car on the way out.
                continue
            if (tx-x)*nx*sign+(ty-y)*ny*sign > .65*reach:
                return tx, ty
    return lane


def _doubles_outlet(frame, leader, point, pressure):
    """Offer a short diagonal return while remaining behind the play."""
    me = frame.me
    d = me.direction
    x, y = d*point[0], d*point[1]
    by = d*frame.ball[1]
    if (frame.kickoff or me.demolished or not me.grounded or not leader.grounded or me.pos[2] > 60.
            or leader.pos[2] > 60. or pressure > .35 or point[2] > 280.
            or min(by, y) < 450. or d*frame.velocity[1] < -180.
            or d*me.pos[1] > by-470. or d*leader.pos[1] > y+120.):
        return
    hits = intercepts(frame)
    eta = hits[leader.id].time
    if eta > 1.1 or any(h.car.team != me.team and h.time < eta+.35 for h in hits.values()):
        return
    # Match the pass planner's maximum backwards reach (1,250 units).
    # Stay central enough to turn back for a counter, even on a wall play.
    ty = min(2600., by-720., y-950.-480.*pressure)
    if y-ty > 1220.:
        return
    if any(c.team != me.team and not c.demolished and d*(c.pos[1]+.4*c.vel[1]) < ty
           and abs(c.pos[0]) < 2450. for c in frame.others):
        return
    cx, cy = d*(me.pos[0]+.25*me.vel[0]), d*(me.pos[1]+.25*me.vel[1])
    candidates = []
    for wing in (-1, 1):
        tx = max(-1480., min(1480., .31*x+wing*1210.))
        if abs(tx-x) < 960.:
            continue
        flight = hypot(tx-x, ty-y)/1500.
        distance = hypot(tx-cx, ty-cy)
        if distance > (eta+flight)*1500.:
            continue
        if clear_lane(frame, (d*tx, d*ty), flight, start=point[:2], delay=eta):
            candidates.append((distance+.25*abs(tx), (tx, ty)))
    if candidates:
        return min(candidates)[1]


def support_target(frame, rank, leader_id, point, *, yielding=False, danger=False, receiving=False,
                   outlet=False):
    """Rank 1 offers an outlet, rank 2 covers. In doubles rank 1 does both."""
    me = frame.me
    d = me.direction
    # Rotate both axes for Orange. Avoid chasing a far forecast through
    # the current play if the ball is moving or bouncing quickly.
    bx, by = d*frame.ball[0], d*frame.ball[1]
    vx, vy = d*frame.velocity[0], d*frame.velocity[1]
    dx, dy = d*point[0]-bx, d*point[1]-by
    lead = min(.85, 960./max(1., hypot(dx, dy)))
    x, y = _bounded(bx+dx*lead, by+dy*lead)
    side = 1 if x >= 0 else -1
    pressure = min(1., max(0., -vy/1750.))
    leader = cover = None
    for car in frame.others:
        if car.demolished:
            continue
        if car.team == me.team:
            if car.id == leader_id:
                leader = car
            else:
                cover = car
            continue
        # A defender turning away from the play should release pressure.
        rx = d*(car.pos[0]+.5*car.vel[0])-x
        ry = d*(car.pos[1]+.5*car.vel[1])-y
        pressure = max(pressure, 1.-hypot(rx, ry)/2050.)

    third = rank >= 2
    last = third or cover is None
    if last and (danger or y < -2450.):
        # Cover the far post on a cross. On an actual shot, narrow the
        # angle by tracking the goal-bound path in front of the line.
        if danger and vy < -1.:
            crossing = max(0., (by+4690.)/-vy)
            lane = max(-790., min(790., bx+vx*crossing)), -4690.
        else:
            lane = -side*min(680., .45*abs(x)), max(-4680., -4270.-pressure*410.)
    elif last:
        depth = (2460. if third else 1720.) + 780.*pressure
        # A ball moving a few units across midfield shouldn't send the
        # supporting car 1260 units across a passing lane in doubles.
        if not third and abs(x) < 300. and abs(me.pos[0]) > 250.:
            side = -1 if d*me.pos[0] > 0 else 1
        offset = 0. if third else -side*630.*(1.-pressure)
        lane = .27*x+offset, min(1450. if third else 2150., y-depth)
        if (outlet and rank == 1 and receiving and not yielding and leader is not None
                and len(frame.others) == 3):
            lane = _doubles_outlet(frame, leader, point, pressure) or lane
    elif danger or y < -2660.:
        # The far post is already assigned. Protect a cutback on the
        # ball side without dragging a second defender through the save.
        wing = 1 if (d*me.pos[0] if abs(x) < 360. else x) >= 0. else -1
        offset = abs(x)-1100. if abs(x) > 2050. else abs(x)+1090.
        lane = wing*offset, max(-3890., y-800.)
    else:
        # Stay available for a diagonal pass. If the last car has been
        # pulled out of position, reduce the risk of an immediate counter.
        covered = d*(cover.pos[1]+.45*cover.vel[1]) < y-780. and abs(cover.pos[0]) < 2650.
        depth = 880.+600.*pressure+(0. if covered else 570.)
        cx = d*(me.pos[0]+.26*me.vel[0])
        cy = d*(me.pos[1]+.26*me.vel[1])

        def cost(target):
            tx, ty = target
            distance = hypot(tx-cx, ty-cy)
            length = hypot(tx-x, ty-y)
            blocked = not clear_lane(frame, (d*tx, d*ty), min(1.35, length/1800.),
                                     start=(d*x, d*y))
            crowded = hypot(tx-d*cover.pos[0], ty-d*cover.pos[1]) < 860.
            return (distance + .25*abs(tx) + 2100.*blocked + 1800.*crowded
                    + max(0., 920.-abs(tx-x))*2.)

        lane = min((_bounded(.32*x+wing*1370., y-depth) for wing in (-side, side)), key=cost)
        # With a defender behind us, step up for a clean square ball.
        # Keep across the play so the first car can still take a shot.
        if receiving and covered and not yielding and pressure < .55 and y > -1100.:
            candidate = _bounded(lane[0], y-100.-450.*pressure)
            if abs(candidate[0]-x) > 1030. and clear_lane(
                    frame, (d*candidate[0], d*candidate[1]), min(1.35, hypot(candidate[0]-x,
                    candidate[1]-y)/1800.), start=(d*x, d*y)):
                lane = candidate
            # A wide carrier with a free touch can center across the box.
            # The second car attacks the opposite lane while the third
            # stays back. Abandon the run if the carrier loses the race.
            if outlet and leader and abs(x) > 1300. and 1000. < y < 3750.:
                hits = intercepts(frame)
                hit = hits[leader.id]
                rival = min((h.time for h in hits.values() if h.car.team != me.team), default=3.)
                if hit.time <= 1.1 and hit.time+.24 < rival and hit.point[2] < 330.:
                    dest = (-side*620., min(3770., y+675.))
                    travel = hypot(d*hit.point[0]-dest[0], d*hit.point[1]-dest[1])/2100.
                    if (hypot(cx-dest[0], cy-dest[1]) < (hit.time+travel)*1650.
                            and clear_lane(frame, (d*dest[0], d*dest[1]), travel,
                                           start=hit.point[:2], delay=hit.time)):
                        lane = dest

    if not danger and not yielding:
        lane = shade(frame, lane, last, leader_id, receiving)
    lane = _bounded(*lane)
    if not (last and danger):
        obstacles = [(bx, by), (x, y)]
        if leader is not None and leader.pos[2] < 370.:
            lx = d*(leader.pos[0]+.28*leader.vel[0])
            ly = d*(leader.pos[1]+.28*leader.vel[1])
            obstacles.append((lx, ly))
            if hypot(lx-x, ly-y) <= 2600.:
                obstacles.append(((lx+x)*.5, (ly+y)*.5))
        lane = _exit(me, lane, obstacles, yielding, last)
    return d*lane[0], d*lane[1], 0.
