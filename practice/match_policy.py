"""Phase 2. Choose a skill from visible match information, without Academy task flags."""
from dataclasses import dataclass
from math import cos, dist, hypot, sin

import numpy as np

from academy_suite import ORDER
from match_context import CONTEXT_WIDTH, encode
from match_guard import incoming
from match_rotation import SIGNALS
from match_plans import PLAN_WIDTH
from neural_intercept import intercepts
from neural_kickoff import kickoff_role

INDEX = {key: i for i, key in enumerate(ORDER)}
N = len(ORDER)
# 5 other seats, a short observation history, scores, role, race and pad state.
BASE_WIDTH = 32 + 5*13 + 4*4 + N
WIDTH = BASE_WIDTH + CONTEXT_WIDTH
CONTEXT_SCALE = .25
HIDDEN = 128


def goal_lane(frame, team):
    """A shot proxy. Require a path through the goal mouth before a rebound."""
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    d = 1 if team == 0 else -1
    if d*vy < 450.:
        return False
    t = (d*5120.-y)/vy
    if not (0 < t < 2.5 and abs(x + vx*t) <= 810):
        return False
    # Estimate intervening floor bounces from the vertical component.
    while t > 1e-6:
        h = min(.1, t)
        z += (vz - 325*h)*h
        vz -= 650*h
        if z < 93:
            z, vz = 93., -.6*vz if vz < -100. else 0.
        if z > 1950:
            return False
        t -= h
    return z < 565.


@dataclass
class Read:
    state: np.ndarray
    bias: np.ndarray
    role: int
    danger: bool
    point: tuple
    race: float


def read(f, previous=None, opening=None, last=None, *, context=None, assignment=None):
    """Team-relative observations. Rank cars by intercept, not by team slot."""
    me = f.me
    d = me.direction
    hits = intercepts(f)
    own = hits.get(me.id)
    eta, point = (own.time, own.point) if own else (3., f.ball)
    mates, rivals = [], []
    for car in f.others:
        (mates if me.team == car.team else rivals).append(car)

    def order(car):
        return (hits[car.id].time if car.id in hits else 4., dist(car.pos, f.ball), car.id)

    mates.sort(key=order)
    rivals.sort(key=order)
    role = sum(order(c) < order(me) for c in mates)
    if assignment is not None:
        role = assignment.rank
    if f.kickoff:
        role = kickoff_role(f) if opening is None else opening
    opponent = order(rivals[0])[0] if rivals else 4.
    danger = bool(incoming(f)) or goal_lane(f, 1-me.team)
    bx, by, bz = f.ball
    x, y, z = me.pos
    vx, vy, vz = f.velocity
    speed = hypot(*me.vel)
    gap = dist(me.pos, f.ball)
    race = opponent-eta
    led = (f.scores[me.team]-f.scores[1-me.team])/5
    data = [x*d/4100, y*d/5200, z/2050, me.vel[0]*d/2300, me.vel[1]*d/2300,
            me.vel[2]/2300, cos(me.yaw)*d, sin(me.yaw)*d, me.pitch/1.6, me.roll/3.15,
            me.boost/100, me.grounded, bool(f.flip_available), f.kickoff, f.touched,
            (bx-x)*d/8200, (by-y)*d/10400, (bz-z)/2050, vx*d/6000, vy*d/6000, vz/6000,
            eta/3, point[0]*d/4100, point[1]*d/5200, point[2]/2050, race/4,
            role/2, danger, led, (300. if f.remaining is None else f.remaining)/300.,
            0 if last is None else (vy-last.velocity[1])*d/6000.,
            0 if last is None else (gap-dist(last.me.pos, last.ball))/1500.]
    for group, limit in ((mates, 2), (rivals, 3)):
        for car in group[:limit]:
            data.extend((1., (car.pos[0]-x)*d/8200, (car.pos[1]-y)*d/10400, car.pos[2]/2050,
                         car.vel[0]*d/2300, car.vel[1]*d/2300, car.vel[2]/2300,
                         cos(car.yaw)*d, sin(car.yaw)*d, car.boost/100., car.grounded,
                         car.demolished, order(car)[0]/4))
        data.extend([0.]*(13*(limit-len(group))))
    for big in (False, True):
        pads = sorted((p for p in f.pads if bool(p[2]) == big),
                      key=lambda p: hypot(p[0]-x, p[1]-y)+1400*p[3])[:2]
        for px, py, _, wait in pads:
            data.extend((1., (px-x)*d/8200, (py-y)*d/10400, wait/10.))
        data.extend([0.]*(4*(2-len(pads))))
    state = np.zeros(WIDTH, np.float32)
    state[:BASE_WIDTH-N] = data
    if previous in INDEX:
        state[BASE_WIDTH-N+INDEX[previous]] = 1.
    state[BASE_WIDTH:] = encode(f, mates, rivals, context)
    bias = np.full(N, -1e4, np.float32)

    def offer(weight, *keys):
        for key in keys:
            i = INDEX[key]
            bias[i] = max(bias[i], weight)

    front = not role
    high = 295 < point[2] < 1500 and eta < 2.25
    wall = abs(x) > 3500 or abs(bx) > 3600
    own_half = by*d < -1200
    close = gap < 740
    if f.kickoff:
        offer(0., ("kickoff", "positioning", "defense")[min(2, role)])
    elif me.demolished:
        offer(0., "recovery")
    elif assignment is not None and not front:
        # In a coordinated team, an emergency has one primary saver and
        # the remaining cars cover the follow-up. Never add a second shot.
        if not me.grounded and (z > 55 or abs(me.roll) > .7):
            offer(2.6, "recovery")
        else:
            offer(2.5, "defense" if danger or own_half or role == 2 else "positioning")
            offer(.8, "pathing")
            if not danger and not assignment.yielding:
                if me.boost < 35:
                    offer(1.4, "small_pads")
                    if not own_half:
                        offer(1.1, "boost")
                if not own_half and role == 1 and assignment.advantage > .15:
                    offer(1.4, "joint_pass")
    elif danger and (front or y*d < by*d):
        offer(2.5, "low_boost_save" if me.boost < 18 else "save")
        offer(.5, "defense", "corner_clear" if wall else "challenge")
        if high and me.boost > 15:
            offer(1., "fast_aerial")
        if not me.grounded:
            offer(1., "air_control", "recovery")
    elif not me.grounded and (z > 55 or abs(me.roll) > .7):
        chasing = front and bz > 240 and race > -.32 and (gap < 900 or high)
        offer(2.6 if not chasing else .35, "recovery")
        offer(1.2, "air_control")
        if chasing:
            offer(2., "aerial")
            offer(.9, "air_dribble", "air_roll_shot")
            if close and mates:
                offer(.5, "redirect")
            if close and f.flip_available:
                offer(.3, "flip_shot")
            if close and bz > z and not f.flip_available:
                offer(-.6, "flip_reset", "chain_reset")
            if wall and close:
                offer(.4, "wall_shot", "wall_pinch", "pancake")
                if by*d < -2100 and f.flip_available:
                    offer(.5, "kuxir")
            if abs(by) > 3550 and not own_half:
                offer(.3, "double_touch", "backboard")
    elif not front:
        offer(2.5, "defense" if own_half or role == 2 else "positioning")
        offer(.8, "pathing")
        if me.boost < 35:
            offer(1.4, "small_pads")
            if not own_half:
                offer(1.1, "boost")
        if not own_half and role == 1 and race > 0:
            offer(.6, "joint_pass")
    else:
        offer(1., "car_control", "pathing")
        offer(.65, "speed" if speed < 2100 else "pacing")
        if gap > 1300 and race > -.2:
            offer(2., "speed")
        if race < -.16:
            offer(2.1, "defense" if own_half else "fake_challenge")
            offer(.6, "reaction", "trajectory")
        if abs(race) < .45:
            offer(2.3, "challenge")
        if own_half and (by*d < -3200 or vy*d < -600):
            offer(2., "corner_clear" if abs(bx)>1950 else "save")
        if high and me.boost > 14 and race > -.35:
            # A high contact can still be a normal aerial. Keep both
            # takeoffs learnable across the overlap, including replay shots.
            offer(2.9, "aerial")
            if point[2] > 480:
                offer(2.9 if point[2] > 600 else 1.6, "fast_aerial")
            if by*d > 2300:
                offer(.8, "air_roll_shot")
        if me.boost < 28 and not close and race > .2:
            offer(1.1, "small_pads")
            if not own_half and gap > 1700:
                offer(.65, "boost")
        if wall and bz > 200:
            offer(1.8, "wall")
            offer(.4, "wall_shot", "backboard_clear" if own_half else "backboard")
        if gap < 1900 and bz < 330:
            offer(2.3 if race > .2 else 1.3, "ground")
            offer(1.6, "power_shot", "flip_shot")
            if by*d > 1600:
                offer(1.3, "placement", "direction")
            if race > .35 and by*d < 2800:
                offer(1.8, "control", "catch" if vz < -200 else "ground_dribble")
                offer(.5, "bounce_dribble", "hook_shot")
                if mates:
                    offer(.9, "pass_play")
            if assignment is not None and mates and race > .15 and by*d > 1600 and abs(bx) > 1350:
                offer(1.6, "pass_play")
            if close and 120 < bz < 260:
                offer(1., "flick", "chip_shoot")
            if close and wall and bz < 160:
                offer(.2, "ground_pinch")
        if gap > 650 and speed > 800:
            offer(.2, "powerslide", "diagonal_flip")
            if speed > 1650 and not own_half and race > .3:
                offer(.25, "demo")
    if not f.kickoff and any(dist(c.pos, me.pos) < 950 and hypot(*c.vel) > 1850 and
                             sum((a-b)*(v-w) for a,b,v,w in zip(me.pos,c.pos,c.vel,me.vel))>0
                             for c in rivals if not c.demolished):
        offer(2., "avoid_demo")
    # Situational options are eligible only when the car and ball can
    # plausibly start them. A choice is an attempt, never a skill pass.
    if not f.kickoff and not me.demolished:
        ahead = (bx-x)*cos(me.yaw)+(by-y)*sin(me.yaw)
        facing = ahead / max(1., gap)
        room = race > .35
        near_ceiling = z > 1790
        if (assignment is None or front) and danger and by*d < -3950 and (z > 220 or abs(y) > 4800):
            offer(.8, "squishy_save")
        if not danger and front:
            if not me.grounded:
                if z < 145 and me.vel[2] < 0 and f.flip_available and speed > 650:
                    offer(1.6, "wave_dash")
                if gap < 500 and bz > z+70 and f.flip_available:
                    offer(.8, "double_jump")
                    if room and z > 400:
                        offer(-.4, "stall")
                if close and z > 300 and facing < -.25 and me.boost > 10:
                    offer(.6, "reverse_aerial")
                if close and z > 275 and room and by*d > 600:
                    if any(dist(c.pos, f.ball) < 1350 for c in rivals if not c.demolished):
                        offer(.15, "air_bump")
                    if wall and bz > 500:
                        offer(-.45, "musty_wall")
                    if previous in ("double_touch", "triple_touch") and f.touched:
                        offer(.5, "triple_touch" if previous == "double_touch" else "quad_touch")
                if z < 160 and me.vel[2] < -550 and abs(me.pitch) > .8 and close and room:
                    offer(-.35, "pogo")
            if near_ceiling and close:
                if bz > 1770:
                    offer(.4, "ceiling_pinch")
                if room:
                    offer(.4, "ceiling_shot")
                    offer(-.45, "musty_ceiling", "ceiling_musty_double")
                    if me.grounded and me.boost < 30:
                        offer(.3, "shuffle")
            if me.grounded and z < 110:
                if facing < -.7 and gap > 800:
                    offer(1., "half_flip")
                if facing > .8 and gap > 2150 and speed < 1800:
                    offer(1.25, "speed_flip")
                if facing > .8 and gap > 1900 and me.boost < 15 and room:
                    offer(.05, "horse_dash", "sonic_flip")
                if close and facing > .55 and bz < 210:
                    offer(.9, "dodge")
                    if rivals and abs(race) < .3:
                        offer(1., "fake")
                if close and 125 < bz < 270 and room:
                    offer(.65, "flick_45", "flick_90", "delayed_flick")
                    if me.boost > 30:
                        offer(.7, "ground_air")
                        if speed < 850:
                            offer(-.35, "hel_jump", "lix_jump")
                if close and by*d > 4050 and 750 < abs(bx) < 1600:
                    offer(.65, "doomsee")
                if close and room and abs(me.roll) > 2.6:
                    offer(-.1, "turtle")
                if abs(me.roll) > .25 and gap > 750 and speed > 1100 and room:
                    offer(-.35, "two_wheel_drift")
        if not danger and not front and speed < 450 and own_half:
            offer(.1, "driving")
        if (assignment is None or front) and not danger and me.boost < 36 and by*d > 2000 and y*d > 1500 and not close:
            if any(big and wait <= 0 and py*d > 0 and hypot(px-x, py-y)<1600
                   for px, py, big, wait in f.pads):
                offer(.6, "boost_steal")
    if previous in INDEX and bias[INDEX[previous]] > -100:
        bias[INDEX[previous]] += .45
    return Read(state, bias, role, danger, point, race)


def infer(weights, obs):
    """CPU inference equivalent of the trainable two-layer actor and critic."""
    x = weights[0] @ obs.state[:BASE_WIDTH] + weights[1]
    if len(weights) >= 7:
        x += CONTEXT_SCALE * (weights[6] @ obs.state[BASE_WIDTH:WIDTH])
    if len(weights) >= 10 and len(obs.state) > WIDTH:
        x += CONTEXT_SCALE * (weights[9] @ obs.state[WIDTH:WIDTH+SIGNALS])
    if len(weights) >= 11 and len(obs.state) > WIDTH+SIGNALS:
        x += CONTEXT_SCALE * (weights[10] @ obs.state[WIDTH+SIGNALS:WIDTH+SIGNALS+PLAN_WIDTH])
    if len(weights) >= 12 and len(obs.state) > WIDTH+SIGNALS+PLAN_WIDTH:
        x += CONTEXT_SCALE * (weights[11] @ obs.state[WIDTH+SIGNALS+PLAN_WIDTH:])
    x = np.tanh(x)
    x = np.tanh(weights[2] @ x + weights[3])
    out = weights[4] @ x + weights[5]
    return out[:N]+obs.bias, float(out[N]), x


def predict(weights, obs):
    return infer(weights, obs)[:2]


def choose(weights, obs, rng=None):
    return decide(weights, obs, rng)[:3]


def decide(weights, obs, rng=None):
    logits, value, hidden = infer(weights, obs)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    i = int(np.argmax(probs)) if rng is None else int(rng.choice(N, p=probs))
    return i, float(np.log(max(probs[i], 1e-20))), value, hidden
