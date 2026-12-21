"""Training-only reads for the first car. No match inputs are overridden."""
from dataclasses import dataclass
from math import atan2, cos, hypot, remainder, sin, tau

import RocketSim as rs

from arena import Controls
from neural_aerial_teacher import plan
from neural_coordination import owns_ball
from neural_intercept import HORIZON, intercepts
from neural_trials import _car


@dataclass(frozen=True, slots=True)
class Race:
    rival: float
    mate: float
    time: float
    high: bool
    short: bool

    def safe(self, eta):
        return eta + .14 < self.mate and eta <= self.rival + .06


def read(frame):
    """An early arrival must still leave a useful line through the ball."""
    me = frame.me
    if (frame.kickoff or frame.touched or me.demolished or not me.grounded
            or me.pos[2] > 35 or owns_ball(frame)):
        return None
    hits = intercepts(frame)
    hit = hits[me.id]
    if not .28 <= hit.time <= 2.5:
        return None
    x, y, z = hit.point
    dx, dy = x - me.pos[0], y - me.pos[1]
    gap = hypot(dx, dy)
    if (gap < 430 or dy * me.direction < .15 * gap or abs(x) > 3680 or abs(y) > 4650
            or cos(me.yaw) * dx + sin(me.yaw) * dy < .88 * gap):
        return None
    mate = rival = HORIZON
    for other in hits.values():
        car = other.car
        if car.team != me.team:
            rival = min(rival, other.time)
        elif car.id != me.id:
            # Leave extra room for a teammate who has already jumped.
            mate = min(mate, other.time - (.16 if not car.grounded else 0.))
    # A rolling ball within one run-up leaves little time to land a flip.
    short = (hit.time <= 1.4 and gap < 2400 and z < 150 and frame.ball[2] < 150
             and abs(frame.velocity[2]) < 150)
    race = Race(rival, mate, hit.time, z > 290, short)
    return race if race.safe(hit.time) else None


def drive(frame, burn=True):
    """Lead the ball. Spend fuel only on a straight, accelerating approach."""
    car = frame.me
    hit = intercepts(frame)[car.id]
    dx, dy = hit.point[0] - car.pos[0], hit.point[1] - car.pos[1]
    turn = remainder(atan2(dy, dx) - car.yaw, tau)
    error = turn - .10 * car.angular[2]
    boost = (burn and car.boost > 0 and abs(turn) < .24 and hypot(dx, dy) > 300
             and hypot(*car.vel) < 2210)
    return Controls(throttle=1., steer=float((error > .07) - (error < -.07)), boost=boost)


def free_intercept(frame):
    """A static-distance teacher may yield even when this car has a clear lead."""
    race = read(frame)
    if (not race or race.time < .38 or race.time > 1.6 or race.mate < race.time + .30
            or race.rival < race.time + .38 or intercepts(frame)[frame.me.id].point[2] > 165):
        return None
    # Leave boost, jumping and the eventual touch open on uncontested balls.
    return dict(throttle=1., steer=drive(frame, False).steer, handbrake=False)


def advice(frame):
    """Sparse imitation targets only. The learner still plays the whole transition."""
    race = read(frame)
    if not race:
        return None
    me = frame.me
    if me.boost < 4:
        # A long straight still permits a dodge or a dash. The ordinary
        # ground teacher would otherwise label every jump here as wrong.
        if not race.high and race.time >= 1.7 and hypot(*me.vel) < 2000:
            return dict(throttle=1., steer=drive(frame, False).steer)
        return None
    if race.high:
        flight = plan(frame)
        if flight and race.safe(flight.eta):
            command = flight.action(frame, 0)
            if flight.launch == 0:
                return dict(throttle=1., jump=True, boost=command.boost, pitch=command.pitch, yaw=command.yaw)
            return dict(throttle=1., steer=command.steer, boost=command.boost)
        # A distant intercept can need a run-up before takeoff is feasible.
        if race.time < 1.65 or me.boost < 50:
            return None
    elif race.rival > race.time + .55 and (race.time < 1.25 or me.boost < 30):
        return None  # time for a controlled possession
    command = drive(frame)
    if hypot(*me.vel) < 2210:
        # Turn toward the projected interception before starting the burn.
        target = dict(throttle=1., steer=command.steer, boost=command.boost)
        if race.short and race.time > .4:
            target["jump"] = False
        return target
    return None


def reset(sim, size, slot, rng, high, lead=0, *, short=False):
    """Moving loose balls, different closing speeds and both sides of midfield."""
    sim._begin(False)
    d = 1 - 2 * (slot % 2)
    u = rng.uniform
    x, y = u(-1850, 1850), u(-1050, 1340)
    z, vz = (u(335, 850), u(-120, 540)) if high else (rs.RLConst.BALL_REST_Z, 0.)
    vx, vy = u(-390, 390), u(-360, 275)
    # Longer approaches play through an actual bounce. Let the learner see
    # early motion, the reversal and the ascent in its normal match memory.
    if lead:
        y *= .35
        if high:
            drop = lead/15 - u(.32, .84)
            z = u(1200, 1800)
            vz = (93 - z)/drop + 325*drop
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x - vx*lead/15, d*(y - vy*lead/15), z),
                                           vel=rs.Vec(vx, d*vy, vz)))
    gap = u(1150, 2060) if high else u(1290, 3200)
    speed = u(370, 1190)
    fuel = u(52, 100) if high else u(13, 95)
    if short:
        gap, speed, fuel = u(1450, 2250), u(650, 1250), u(30, 90)
    run = 485*lead/15
    gap = min(4270-run, gap)
    cx, cy = x + gap*u(-.43, .43), y - gap
    yaw = atan2(d*(gap + vy), x + vx - cx) + u(-.24, .24)
    sim._cars[slot].set_state(_car(cx - run*cos(yaw), d*cy - run*sin(yaw), 17, yaw, speed, fuel))
    challengers = list(range(1 - slot % 2, 2 * size, 2))
    support = [i for i in range(slot % 2, 2 * size, 2) if i != slot]
    rng.shuffle(challengers)
    rng.shuffle(support)

    def place(i, px, py, pace):
        heading = atan2(d*(y - py), x - px) + u(-.22, .22)
        sim._cars[i].set_state(_car(px, d*py, 17, heading, pace, u(20, 95)))

    side = -1 if x > 0 else 1
    # The nearest rival can beat, tie or trail the learner. During ordinary
    # team practice either side can take the first touch.
    press = u(1400, 3150) if high else min(3250, gap*u(.86, 1.4) + 180)
    if short:
        press = gap + u(410, 1060)
    place(challengers[0], x + side*u(100, 1050), y + min(4390, press+run), u(400, 1270))
    if size > 1:
        place(support[0], side*u(2240, 3150), y - u(1480, 3070), u(190, 880))
        place(challengers[1], side*u(1920, 2900), y + u(1130, 2770), u(320, 860))
    if size == 3:
        place(support[1], u(-640, 640), u(-4690, -4400), u(150, 510))
        place(challengers[2], -side*u(230, 680), u(4230, 4590), u(150, 570))
    sim._observe()
