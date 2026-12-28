"""Short, hypothetical plays from a single visible match frame.

Use the shared ball forecast until first contact. After that, compare plausible
outgoing lanes, not a prediction that a chosen touch will actually succeed.
"""
from dataclasses import dataclass
from math import cos, hypot, sin

import numpy as np

from academy_suite import ORDER
from arena import Vec
from neural_intercept import intercepts

PLAN_WIDTH = 32
_INDEX = {key: i for i, key in enumerate(ORDER)}
_SHOT = ("ground", "placement", "direction", "power_shot", "flip_shot", "hook_shot",
         "chip_shoot", "redirect", "air_roll_shot", "wall_shot", "ceiling_shot",
         "flick", "flick_45", "flick_90", "delayed_flick")
_CARRY = ("control", "catch", "ground_dribble", "bounce_dribble", "air_dribble")
_CLEAR = ("save", "low_boost_save", "corner_clear", "squishy_save", "backboard_clear", "reaction")


@dataclass(slots=True)
class Plan:
    bias: np.ndarray
    count: int
    features: np.ndarray
    destinations: dict[str, Vec]

    def target(self, key):
        """World-space ball destination, or pad center for a pickup."""
        return self.destinations.get(key)


def _clip(x):
    return max(-1., min(1., x))


def _window(rivals, start, delta, eta, travel, arc):
    """Space remaining when a rival crosses the lane or reaches its end.

    Coast along the observed velocity, allowing a wider range of changes
    with time, available boost and facing. Check the closest pass as well
    as the destination so a defender halfway down a pass can cut it out.
    """
    x, y, z = start
    dx, dy, dz = delta
    margin = 5000.
    for car, fx, fy in rivals:
        cx, cy, cz = car.pos
        vx, vy, vz = car.vel
        coast = min(.65, eta)
        rx, ry = cx + vx*coast - x, cy + vy*coast - y
        moving = min(.65-coast, travel)
        ux, uy = dx-vx*moving, dy-vy*moving
        near = min(1., max(0., (rx*ux + ry*uy)/max(1., ux*ux+uy*uy)))
        for p in ((near, 1.) if near < .92 else (1.,)):
            t = eta + travel*p
            ax, ay = p*ux-rx, p*uy-ry
            height = z + p*dz + arc*p*(1.-p)
            projected = cz if car.grounded else max(17., cz + (vz-325*t)*t)
            gap = hypot(ax, ay, height-projected)
            turn = .16*(1.-(ax*fx+ay*fy)/max(1., gap))
            run = max(0., t-turn)
            reach = min(2200.*run, 760.*run*run + 500.*run*min(run, car.boost*.03))
            margin = min(margin, gap-175.-reach)
    return margin/(350.+abs(margin))


def finish_window(rivals, point, delay, d):
    """Best of center and both posts at the estimated time of the next strike."""
    x, y, z = point
    depth = 5120.-d*y
    if not 100. < depth < 6000. or z > 760.:
        return -1.
    best = -1.
    for goal in (-590., 0., 590.):
        dx = goal-x
        if abs(dx)*93. >= (790.-abs(goal))*depth:
            continue
        flight = hypot(dx, depth)/2050.
        margin = _window(rivals, point, (dx, d*depth, 155.-z), delay, flight,
                         min(1500., 325.*flight**2))
        best = max(best, min(1., margin)-.09*flight)
    return best


def _routes(frame, result, anchor, slack):
    """Compare detours via pads which can be collected en route to the play."""
    me = frame.me
    x, y, _ = me.pos
    gx, gy = anchor
    direct = hypot(gx-x, gy-y)
    braking = min(.5, hypot(*me.vel)/3500.)
    routes = {}
    for px, py, big, wait in frame.pads:
        gap = hypot(px-x, py-y)
        if gap > 3000 or wait > gap/2300.:
            continue
        result.count += 1
        extra = gap + hypot(gx-px, gy-py)-direct
        # Turning back for a pad also costs time, even for a short detour.
        closing = ((px-x)*me.vel[0]+(py-y)*me.vel[1])/max(1., gap)
        extra += max(0., -closing)*braking
        utility = _clip((40.-me.boost)/42. + (.24 if big else 0.)
                        - extra/950. - gap/4600. - max(0., extra/1600.-slack))
        if big:
            keys = ("boost", "boost_steal") if me.direction*py > 0 else ("boost",)
        else:
            keys = ("boost", "small_pads")
        for key in keys:
            if key not in routes or utility > routes[key][0]:
                routes[key] = (utility, (px, py, 0.))
    return routes


def plan(frame, obs, assignment=None, *, play=None):
    """Compare shot, carry, clear, outlet and rotation options without unmasking skills."""
    features = np.zeros(PLAN_WIDTH, np.float32)
    result = Plan(np.zeros(len(ORDER), np.float32), 0, features, {})
    me = frame.me
    if me.demolished or frame.kickoff:
        return result

    def prefer(keys, quality, target=None):
        adjustment = .7*_clip(quality)
        for key in keys:
            i = _INDEX[key]
            if obs.bias[i] > -100.:
                result.bias[i] = adjustment
            if target is not None:
                result.destinations[key] = target

    hits = intercepts(frame)
    d = me.direction
    mates = [c for c in frame.others if c.team == me.team and not c.demolished]
    rivals = [(c, cos(c.yaw), sin(c.yaw)) for c in frame.others
              if c.team != me.team and not c.demolished]
    # A supporting car evaluates what its teammate can create. It still uses
    # its own support/cover motor, never an instruction to double-commit.
    support = obs.role > 0 and bool(mates) and (assignment is not None or not obs.danger)
    if assignment is not None:
        striker = hits[assignment.leader].car
    else:
        striker = min(mates, key=lambda c: hits[c.id].time) if support else me
    outlets = [c for c in (me, *mates) if c.id != striker.id]
    hit = hits[striker.id]
    eta, origin = hit.time, hit.point
    x, y, z = origin
    race = min((hits[c.id].time for c, _, _ in rivals), default=4.) - eta
    room = _clip(race/.6)
    cover = any(d*(c.pos[1] + .45*c.vel[1] - y) < -450 and
                abs(c.pos[0]+.45*c.vel[0]) < 2600 for c in outlets)
    late = 0. if frame.remaining is None else max(0., 1.-frame.remaining/45.)
    urgency = late*_clip(frame.scores[1-me.team]-frame.scores[me.team])
    exposure = (0. if cover else .25) + .18*max(0., -urgency)
    defensive = _clip(-d*y/3400. + .65*obs.danger - .3*room)
    # Feed the approaching threat into the existing pressure estimate for
    # the selector and value network. Only a released shot forces a save.
    if play and play.team != me.team:
        if play.shot:
            defensive = max(defensive, _clip(1.4-.22*play.shot[-1][0]))
        elif play.receiver is not None:
            defensive = max(defensive, _clip(-d*play.point[1]/3400.-.12*play.arrival))

    ax, ay = x-striker.pos[0], y-striker.pos[1]
    if hypot(ax, ay) < 100:
        ax, ay = cos(striker.yaw), sin(striker.yaw)
    approach = max(1., hypot(ax, ay))
    speed = min(2300., hypot(*striker.vel)+eta*(1400 if striker.boost > 0 else 750))

    # Compare a carry or pass with what a defender can do after it.
    create = (not obs.danger and eta < 1.25 and race > .12 and bool(rivals)
              and z < 340. and -1200. < d*y < 4370.)
    pressure = []
    if create:
        for c, _, _ in rivals:
            rx, ry = c.pos[0]-x, c.pos[1]-y
            gap = max(1., hypot(rx, ry))
            closing = -(rx*c.vel[0]+ry*c.vel[1])/gap
            if closing > 400. and ry*d > 0 and gap < 2550.:
                pressure.append((gap/closing, rx, c.vel[0]))

    # Each lane contributes quality, interception margin, follow-up value,
    # team-relative direction and flight time for the learned selector.
    def lane(slot, target, power, value, follow, loft=True):
        result.count += 1
        dx, dy, dz = target[0]-x, target[1]-y, target[2]-z
        gap = max(1., hypot(dx, dy))
        alignment = (dx*ax+dy*ay)/(gap*approach)
        incoming = (dx*hit.velocity[0]+dy*hit.velocity[1])/gap
        pace = max(600., power + .22*incoming + (.35*speed if loft else 0.))
        travel = gap/pace
        travel *= 1.+.015*travel
        arc = min(1500., 325.*travel**2) if loft else 0.
        safe = _window(rivals, origin, (dx, dy, dz), eta, travel, arc)
        if create and slot in (1, 3) and safe > -.4:
            # Project where an oncoming defender would cross the current
            # approach. Prefer a touch across the defender's momentum.
            opening = finish_window(rivals, target, eta+travel, d)
            follow = .62*follow+.38*opening
            value += .25*opening
            if pressure and abs(dx) > 400.:
                t, rx, vx = min(pressure)
                if eta < t < eta+travel+.35:
                    cross = rx+min(.85, t)*vx
                    cut = _clip(-cross*dx/(400.*gap))
                    value += .45*cut
                    follow = _clip(follow+.30*cut)
        quality = (value + .85*safe + .2*follow - (.38+exposure)*max(0., -safe)
                   - .38*(1.-alignment) - .19*travel)
        i = 6*slot
        if features[i+5] == 0 or quality > features[i]:
            features[i:i+6] = quality, safe, follow, d*dx/gap, d*dy/gap, min(1., travel/3.)
            return target

    shot = carry = clear = outlet = None
    receiver = None
    for side in (0, -1, 1):
        # Stay inside the posts. A steep near-post entry needs extra room.
        gx = side*d*630.
        if d*y < 5120 and abs(x-gx)*93. < (790.-abs(gx))*(5120.-d*y):
            shot = lane(0, (gx, 5120.*d, 155.), 2000., .2+.15*urgency-.08*abs(side), 0.) or shot
        tx = max(-3680., min(3680., .92*x+side*d*680.))
        ty = d*min(4700., 7850.-abs(tx), d*y+(620. if side else 830.))
        if d*(ty-y) > 100:
            follow = _clip(1.-abs(speed-1100.)/1450.-.55*abs(side))
            carry = lane(1, (tx, ty, 93.), 1020., .25*room-.28*defensive,
                         follow, loft=False) or carry
        if side and d*y < 3000:
            gx = side*d*3580.
            # A clearance across our own goal is dangerous even if the
            # nearest challenger appears to be moving away.
            cross = .9 if x*gx < 0 and d*y < -2500 and abs(x) > 450 else 0.
            gy = d*min(4200., d*y+2050.)
            clear = lane(2, (gx, gy, 240.), 1780., defensive-cross, 0.) or clear
    for mate in outlets:
        mx, my, mz = mate.pos
        lead = min(.85, eta + hypot(mx-x, my-y)/2250.)
        tx = max(-3600., min(3600., mx+lead*mate.vel[0]))
        ty = max(-4200., min(4200., my+lead*mate.vel[1]))
        gap = hypot(tx-x, ty-y)
        if not 800. <= gap <= 5500. or d*(ty-y) < -1250 or d*ty < -3600:
            continue
        facing = ((x-tx)*cos(mate.yaw)+(y-ty)*sin(mate.yaw))/gap
        follow = _clip(.5+.35*facing+.2*mate.boost/100.-max(0., mz-250.)/750.)
        option = lane(3, (tx, ty, 120.), 1500., .22*d*(ty-y)/gap, follow)
        if option:
            receiver, outlet = mate.id, option

    scores = [float(features[i]) if features[i+5] else -1. for i in range(0, 24, 6)]
    for i in range(0, 24, 6):
        features[i] = _clip(float(features[i]))
    features[24:29] = cover, urgency, room, defensive, min(1., eta/3.)
    if not support:
        prefer(_SHOT, scores[0]+.3*room, shot)
        prefer(_CARRY, scores[1]+.25*room, carry)
        prefer(_CLEAR, max(.6, scores[2]) if obs.danger else scores[2], clear)
        prefer(("pass_play",), scores[3]+.12*room, outlet)
        prefer(("challenge",), .45-abs(room))
    else:
        prefer(("joint_pass",), scores[3] if receiver == me.id else -.8)
    prefer(("defense", "fake_challenge"), .5*defensive-.45*room+exposure)
    prefer(("positioning", "pathing"), .2+.25*room if support else -.2*room)
    anchor = (.65*x, .65*y-d*1650.) if support else (x, y)
    routes = _routes(frame, result, anchor, .5 if support else max(0., race-.15))
    for i, key in enumerate(("small_pads", "boost", "boost_steal"), 29):
        score, pad = routes.get(key, (-1., None))
        features[i] = score
        prefer((key,), score, pad)
    return result
