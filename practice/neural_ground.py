"""Controlled first touches, finishing, saves and changes of direction in Soccar."""
from math import atan2, cos, dist, hypot, pi, sin

import RocketSim as rs

from arena import Controls
from neural_trials import _car

FLICKS = ("flick", "flick_45", "flick_90", "delayed_flick")
FLICK_LAUNCH = (240, 1150, 400)  # Upward speed, upfield speed, total change, in uu/s.
SLIDE_HOLD = .12
SLIDE_SPEED = 600.
SLIDE_YAW = .6
SLIDE_LATERAL = 250.
SLIDE_ANGLE = 15
SLIDE_SINE = sin(SLIDE_ANGLE * pi / 180)
SLIDE_WIDTH = 350.
SLIDE_DEPTH = 600.
SLIDE_GRIP = .05
PACE_HOLD = .45
PACE_SLIP = 40.
SKILLS = ("control", "ground_dribble", "pacing", "speed", "boost", "pathing",
          "direction", "placement", "save", "car_control", *FLICKS, "powerslide")
DEMOS = SKILLS


def resource_control(before, after, command, controlled=False):
    """Small per-decision signal during play. The caller budgets it per possession."""
    car = before.me
    if (not car.grounded or not after.me.grounded or car.demolished or after.me.demolished
            or car.pos[2] > 45 or command.jump or before.kickoff):
        return 0.
    spending = command.boost and car.boost > 0
    speed = cos(car.yaw) * car.vel[0] + sin(car.yaw) * car.vel[1]
    if spending and speed > rs.RLConst.CAR_MAX_SPEED - 40 and not command.steer:
        return -.008
    # A race, a high ball or a shooting opportunity can justify hard acceleration.
    # Judge economical ground approaches only when the player has room.
    d = car.direction
    if (before.ball[2] > 220 or d * before.ball[1] > 2400
            or dist(car.pos[:2], before.ball[:2]) > 950
            or any(c.team != car.team and not c.demolished and dist(c.pos, before.ball) < 1500
                   for c in before.others)):
        return 0.
    if (spending and _aligned(car, before.ball) > .9 and d * car.vel[1] > 1000
            and (car.vel[1] - before.velocity[1]) * d > 650):
        return -.004
    # Reward progress only while keeping the ball reachable. A nearby car
    # following a teammate's touch, or a ball rolling away, earns nothing.
    if not (controlled or after.touched):
        return 0.
    travel = d * (after.ball[1] - before.ball[1])
    if (travel < 16 or d * after.me.vel[1] <= 260 or after.ball[2] > 215
            or dist(after.me.pos[:2], after.ball[:2]) > 245
            or d * (after.ball[1] - after.me.pos[1]) < -45
            or dist(after.velocity[:2], after.me.vel[:2]) > 380):
        return 0.
    return .008 * min(1., travel / 40)


def reset(sim, size, slot, skill, rng, level, *, academy=False):
    if (size not in (1, 2, 3) or len(sim._cars) != size * 2 or not 0 <= slot < size * 2
            or skill not in SKILLS or not 0 <= level <= 1):
        raise ValueError("Invalid ground drill")
    sim._begin(False)
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    u = rng.uniform
    x, y, z = u(-600, 600), d * u(-600, 600), rs.RLConst.BALL_REST_Z
    vx, vy, vz = 0, d * u(150, 350), 0
    gap, speed, boost = 600 + 650 * level, u(650, 850), 70
    offset, angle = side * u(0, 40 + 300 * level), 0
    if skill in FLICKS:
        # Flicks isolate the release after a short, balanced carry.
        gap, offset = u(30, 50) + 25 * level, side * u(0, 8 + 20 * level)
        z = 168 + level * 65
        vx, vy = u(-60, 60) * level, d * (speed - 45 - 90 * level)
    elif skill == "ground_dribble":
        # Arrive under a falling ball, then balance it through fresh contacts.
        gap, offset = u(66, 88) + 32 * level, side * u(0, 6 + 20 * level)
        z = 206 + level * 60
        vx, vy = -side * u(105, 150 + 90 * level), d * (speed - 125 - 90 * level)
    elif skill in ("control", "pacing"):
        # Even the easiest ball drifts across the approach. A fixed throttle
        # rhythm used to keep both bodies aligned from spawn to completion.
        gap = 360 + (260 if skill == "control" else 450) * level
        vy = d * (u(350, 650) if skill == "control" else u(750, 950))
        speed = abs(vy) + (250 if skill == "control" else 650)
        vx = -side * u(110, 165 + 125 * level)
        offset *= .5
    elif skill in ("speed", "boost", "pathing"):
        gap = 1940 + 610 * level
        speed = 820 if skill == "speed" else 960
        if skill == "speed":
            angle = d * side * u(.38, .48 + .12 * level)
        if skill == "boost":
            angle = d * side * u(.14, .21 + .2 * level)
            # Vary the usable budget independently of speed. A five-tick
            # burn can fit at one start but dip into reserves at another.
            boost = u(32 - 7 * level, 32 + 4 * level)
            speed = u(960 - 50 * level, 960 + 80 * level)
            # Longer routes need more open space. Don't teach a driver to
            # save fuel when doing so guarantees losing the race.
            y -= d * 1400 * level
        if skill == "pathing":
            vx = side * (680 + 550 * level)
            # Start facing away from the crossing lane. The previous
            # approach pointed almost exactly at the future intercept.
            offset = -side * (90 + 310 * level)
            angle = side * d * u(.14, .27)
    elif skill in ("direction", "placement"):
        # An offset defender marks one lane. The opposite lane is open.
        if skill == "direction":
            # The open 30 degree line must pass through the net, with room
            # to measure 1,200 uu of forward travel before the goal line.
            # Leave space for drift during the run-up and for the full ball
            # at the post. Keep varying the distance and finish position.
            y = d * 3000 + .2 * y
            x = side * (u(385, 535) - (5120 - d*y - 65) / 3**.5)
        else:
            x, y = -side * u(0, 150), d * 2700
        vx, vy = u(-130, 130) * level, 80 * d
        gap += u(220, 350)
        offset = -side * (u(245, 355) if skill == "direction" else u(100, 180)) + u(-350, 350) * level
        # The open lane must be aimed for. A straight drive misses the ball.
        angle = d * side * u(.30, .38 + .18 * level)
        speed = 920
    elif skill == "save":
        x, y = u(-1050, 1050), -d * u(1450, 1950)
        if academy:
            # A faster, lofted cross needs room to turn and take off.
            # Retain the speed, goal-line target and full height range.
            y += d * 1100. * max(0., level-.5)
        target = side * u(180, 650)
        vy = -d * (1450 + 1200 * level)
        vx = (target - x) * abs(vy) / (5120 - abs(y))
        vz = u(0, 450) * level
        gap, speed = 4540 - abs(y), 300
        # Start on the other side of the shot line from the intercept.
        offset = (target - x) * .7 - side * u(490, 665 - 45 * level)
    elif skill in ("powerslide", "car_control"):
        gap, speed = 1050 + 620 * level, u(1100, 1300) if skill == "powerslide" else 1200
        angle = d * side * ((1.94 if skill == "powerslide" else .87) + .55 * level)
        vx = -side * u(0, 300) * level

    # The first drop, follow-up contact and full carry can take two seconds.
    # At longer distances start farther from the approaching defenders.
    if skill == "ground_dribble":
        y -= d * (550 + 2440 * level)
    if skill in ("control", "pacing"):
        y -= d * (2200 if skill == "control" else 1200) * level
    # A small initial offset should not point the car sideways under a carry.
    yaw = (d * pi / 2 if skill in ("ground_dribble", "control", "pacing", *FLICKS)
           else atan2(d * gap, -offset)) + angle
    if skill == "save":
        yaw = d * pi / 2 + d * side * .16
        if academy:
            # The shortest crosses arrive before a defender facing away
            # can turn back through the shot and square up to the ball.
            yaw -= d * side * max(0., level-.4) * .53
    learner = _car(x + offset, y - d * gap, 17, yaw, speed, boost)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz)))
    allies, rivals = iter((side, -side)), iter((0, side, -side))
    for i, car in enumerate(sim._cars):
        if i == slot:
            car.set_state(learner)
            continue
        ally = i % 2 == slot % 2
        lane = next(allies if ally else rivals)
        cx = lane * 2750 + u(-180, 180)
        cy = d * (-3900 if ally else 3850 - 1000 * level)
        if not ally and not lane and skill in ("placement", "direction"):
            # Start the keeper at the closed post for the nearer shot.
            # A keeper already rushing out can reach the pass before the
            # fastest angled approach on the longest direction starts.
            cx = -side * (510 if skill == "placement" else 630)
            cy = d * (4700 if skill == "placement" else 5050)
        car.set_state(_car(cx, cy, 17, atan2(y - cy, x - cx), 300, u(25, 75)))
    sim._observe()
    return _Ground(slot, skill, sim.frame(slot), side, level)


def _track(frame, lead=.35):
    """Match the ball's lateral drift and unwind the turn as the car catches up."""
    car = frame.me
    miss = frame.ball[0] - car.pos[0] + lead * (frame.velocity[0] - car.vel[0])
    error = -car.direction * miss / max(100., lead * abs(car.vel[1])) - .09 * car.angular[2]
    return int(error > .06) - int(error < -.06)


def _controlled_turn(frame, variant=0, *, slide=False):
    """Aim through a rolling ball and unwind the wheel before the first touch."""
    car = frame.me
    dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
    vx, vy = frame.velocity[:2]
    gap = max(1., hypot(dx, dy))
    speed = hypot(*car.vel[:2])
    closing = max(650., min(2300., speed + 300.) - (vx*dx + vy*dy) / gap)
    # Aim for the last decision before contact. The car and ball centers
    # are still separated at impact, and a full steering pulse lasts 1/15 s.
    offset, damping, dead, release = (185., .032, .026, 240.) if slide else (
        (198., .056, .03, 245.), (175., .065, .02, 260.), (220., .05, .04, 235.))[variant]
    if slide and gap < 580. and speed > 1300.:
        # At speed a single decision can span a car length. Project the
        # last pre-contact frame, allowing for acceleration into the hit.
        reach = 148. + (speed + 60. - (vx*dx + vy*dy)/gap) / 15
        for steps, damp, band in ((1, .032, .023), (2, .065, .055)):
            x = dx + steps*(vx - car.vel[0])/15
            y = dy + steps*(vy - car.vel[1])/15
            projected = hypot(x, y)
            if steps == 1 and projected <= 144.:
                return Controls(throttle=1.)
            if 144. + (steps-1)*6 < projected < reach + (steps-1)*10:
                error = atan2(y, x) - car.yaw
                turn = atan2(sin(error), cos(error)) - damp * car.angular[2]
                return Controls(throttle=1., steer=int(turn > band) - int(turn < -band))
    lead = max(0., gap - offset) / closing
    bearing = atan2(dy + vy*lead, dx + vx*lead) - car.yaw
    angle = atan2(sin(bearing), cos(bearing))
    turn = angle - damping * car.angular[2]
    steer = (int(turn > dead) - int(turn < -dead)) if gap > release else 0
    return Controls(throttle=1., steer=steer, boost=abs(angle) < .36 and speed < 2300.)


def _flick(name, variant):
    """Time the lift from actual hood contact and finish the turn in the air."""
    contact = lift = None
    turn = heading = 0.
    dodge = {"flick": 4, "delayed_flick": 7, "flick_45": 7, "flick_90": 10}[name]
    # Different balances change which part of the hood launches the ball.
    target = (58 if name == "flick_90" else 54) + (0, -8, 5)[variant % 3]

    def drive(frame):
        nonlocal contact, lift, turn, heading
        car = frame.me
        if lift is None:
            if frame.touched and contact is None:
                contact = frame.time
            x, y, z = (b - a for a, b in zip(car.pos, frame.ball))
            vx, vy = (b - a for a, b in zip(car.vel[:2], frame.velocity))
            gap = car.direction * (y + .25 * vy)
            if contact is None or frame.time - contact < .2 - 1e-6 or gap < 0 or z > 150:
                throttle = int(gap > target or (contact is None and z < 142))
                return Controls(throttle=throttle, steer=_track(frame) if contact is None else 0)
            lift, heading = frame.time, car.yaw
            if name in ("flick_45", "flick_90"):
                turn = car.direction * (1 if x + .2 * vx > 0 else -1)
        tick = round((frame.time - lift) * 15)
        yaw = -turn if tick == dodge else 0
        if turn and tick < dodge:
            remaining = (dodge - tick) / 15
            desired = pi / 2 if name == "flick_90" else pi / 4
            delta = car.yaw - heading
            projected = atan2(sin(delta), cos(delta)) + remaining * car.angular[2]
            if desired - turn * projected > .25 * remaining:
                yaw = turn
        return Controls(throttle=int(tick == 2), jump=tick < 3 or tick == dodge,
                        boost=tick < (2 if variant % 3 == 1 else 3),
                        pitch=(1 if name == "flick_90" else -1) if tick == dodge else 0,
                        yaw=yaw)

    return [drive] * 42


def _cut_offset(name, frame):
    """Estimate the horizontal offset for a shot into the unguarded lane."""
    car = frame.me
    defender = min((c for c in frame.others if c.team != car.team), key=lambda c: abs(c.pos[0]))
    side = 1 if defender.pos[0] < 0 else -1
    x, y = frame.ball[:2]
    dx, dy = (x - car.pos[0]) * side, (y - car.pos[1]) * car.direction
    drift = frame.velocity[0] * side
    delta = car.yaw - car.direction * pi / 2
    heading = atan2(sin(delta), cos(delta)) * car.direction * side
    # Local linear estimates calibrated on independent simulated run-ups.
    # Placement aims at a point on the goal line, direction at an angle.
    if name == "placement":
        offset = 20. - .10*x*side - .24*drift - .14*dx + .03*dy - 25*heading
    else:
        offset = 74. - .047*drift - .032*dx + .01*dy - 8*heading
    return side * offset


def _boost_approach(frame0, variant):
    """Straighten under feedback, accelerate once, then finish on throttle."""
    # A pickup on the run cannot extend the original spending allowance.
    budget = min(13., frame0.me.boost - 18.)
    ticks = int(budget * 15 / rs.RLConst.BOOST_USED_PER_SECOND)
    bearing_limit, cruise = ((.10, 1430.), (.14, 1480.), (.07, 1340.))[variant % 3]
    started = False

    def drive(frame):
        nonlocal started, ticks
        car = frame.me
        dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
        angle = atan2(dy, dx) - car.yaw
        bearing = atan2(sin(angle), cos(angle))
        steer = max(-1., min(1., 5 * (bearing - .07 * car.angular[2])))
        gap = hypot(dx, dy)
        burn = (ticks > 0 and abs(bearing) < bearing_limit and gap > 900
                and hypot(*car.vel[:2]) < cruise + .08 * (gap - 2040))
        if burn:
            started = True
            ticks -= 1
        elif started:
            ticks = 0
        return Controls(throttle=1., steer=steer, boost=burn)

    return [drive] * 42


def _settle(name, variant):
    """Lead the drifting ball, ease into contact, then follow its new velocity."""
    pace = name == "pacing"
    closing = ((242., 220., 260.) if pace else (260., 232., 288.))[variant % 3]
    touched, driving = False, 0

    def drive(frame):
        nonlocal touched, driving
        touched |= frame.touched
        car = frame.me
        d = car.direction
        x, y = (d*(b-a) for a, b in zip(car.pos[:2], frame.ball))
        u, v = (d*s for s in car.vel[:2])
        vx, vy = (d*s for s in frame.velocity[:2])
        if not touched:
            # Allow a longer run-up to build speed, then meter the brake.
            steer = -4.5*(x/.31 + vx-u)/max(480., v) - .36*car.angular[2]
            excess = v - vy - min(680., closing + 1.65*(y-165.))
            pedal = (15.-excess)/160. if excess > 15. else float(excess <= -37.)
        else:
            steer = -4.3*(atan2(vx, vy)-atan2(u, v)) - .34*car.angular[2]
            speed = hypot(u, v)
            rel = speed - hypot(vx, vy)
            gain = max(8., (1600.-1.03*speed)/15.)
            if pace:
                # Leave room for rolling friction. Once established, feather
                # the throttle or coast instead of repeatedly tapping brake.
                pedal = max(.105 if driving < 2 else .016, (-rel-15.)/gain) if rel < 1. else 0.
            else:
                pedal = max(.115, (24.-rel)/gain)
            driving += pedal > .1
        return Controls(throttle=max(-1., min(1., pedal)), steer=max(-1., min(1., steer)))

    return [drive] * 60


def demonstration(name, frame0, rng, *, variant=0):
    """Propose fixed actions or feedback controls. A separate simulation verifies them."""
    if name == "car_control":
        return [lambda frame: _controlled_turn(frame, variant)] * 42
    if name == "boost":
        return _boost_approach(frame0, variant)
    if name in ("speed", "powerslide"):
        lift = None

        def accelerate(frame):
            nonlocal lift
            car = frame.me
            dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
            angle = atan2(dy, dx) - car.yaw
            bearing = atan2(sin(angle), cos(angle))
            turn = bearing - .09 * car.angular[2]
            steer = int(turn > .075) - int(turn < -.075)
            if not variant and name != "powerslide":
                return Controls(throttle=1., steer=steer, boost=abs(turn) < .36)
            if name == "powerslide":
                # Scrub some speed before breaking rear traction. Release the
                # handbrake as the nose swings ahead of the travel direction.
                tick = round(frame.time * 15)
                shorter = variant % 3 == 2
                if tick < (4 if shorter else 5):
                    return Controls(throttle=-1. if tick < 2 else 1., steer=1 if bearing > 0 else -1,
                                    handbrake=tick >= 1)
                return Controls(throttle=1., steer=_controlled_turn(frame, slide=True).steer,
                                boost=tick >= (6, 8, 7)[variant % 3] and abs(bearing) < (1.4 if shorter else 1.85))
            # Short approaches can run out of space to reach supersonic.
            # Use a forward dodge while there is room for the second jump.
            if (lift is None and hypot(dx, dy) < (800 if variant == 1 else 900)
                    and hypot(*car.vel[:2]) < 2100 and abs(bearing) < .2):
                lift = frame.time
            tick = round((frame.time - lift) * 15) if lift is not None else -1
            return Controls(throttle=1., steer=steer, boost=True, jump=tick in (0, 2),
                            pitch=-1 if tick == 2 else int(2 < tick <= 6))

        return [accelerate] * 42
    if name in ("direction", "placement", "pathing", "save"):
        # Aim slightly behind the moving ball. A shot needs a contact point
        # toward the unguarded side, a save needs the projected crossing.
        shooting = name in ("direction", "placement")
        cut = _cut_offset(name, frame0) + (0., -5., 5.)[variant % 3] if shooting else 0.
        lift = None

        def approach(frame):
            nonlocal lift
            car = frame.me
            if name == "placement" and frame.velocity[1] * car.direction > 600:
                return Controls()
            dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
            minimum = 1000. if name == "pathing" else 650.
            closing = max(minimum, hypot(*car.vel[:2])) - car.direction * frame.velocity[1]
            eta = max(0., hypot(dx, dy) - 130.) / max(300., closing)
            dx += frame.velocity[0] * eta
            dy += frame.velocity[1] * eta
            if shooting:
                dx -= cut
                dy -= car.direction * 80
            if name == "save":
                # Intercept a fast incoming shot early enough to turn its
                # momentum away from the net. Meet higher shots with a jump.
                wing = 1 if dx + car.pos[0] > 0 else -1
                dx -= wing * (15., -40., 40.)[variant % 3]
                if (lift is None and hypot(dx, dy) < 550
                        and frame.ball[2] > 125 and variant % 3 != 2):
                    lift = frame.time
            error = atan2(dy, dx) - car.yaw - (.056 if shooting else .09) * car.angular[2]
            angle = atan2(sin(error), cos(error))
            dead = .03 if shooting else .075
            steer = int(angle > dead) - int(angle < -dead)
            tick = round((frame.time - lift) * 15) if lift is not None else -1
            burn = abs(angle) < (.36 if shooting else (.6, .36, .8)[variant % 3])
            return Controls(throttle=1, steer=steer, boost=burn, jump=tick in (0, 2),
                            pitch=-1 if tick == 2 else 0)

        return [approach] * (60 if name == "placement" else 42)
    if name in ("control", "pacing"):
        return _settle(name, variant)
    if name == "ground_dribble":
        from neural_dribble import signals
        lead = (.11, .13, .10)[variant % 3]

        def balance(frame):
            # Center the moving ball on the car's hood as it turns. A
            # field-axis correction leaves it off center on a diagonal.
            (gap, drift, *_), (offset, slip, turn), _ = signals(frame, False)
            return Controls(throttle=max(-1., min(1., 2.*gap + .92*drift - .50)),
                            steer=max(-1., min(1., 4.*(offset/lead + slip - .08*turn))))

        return [balance] * 36
    if name in FLICKS:
        return _flick(name, variant)
    raise ValueError("Unknown ground demonstration")


def _aligned(car, target):
    dx, dy = target[0] - car.pos[0], target[1] - car.pos[1]
    return (cos(car.yaw) * dx + sin(car.yaw) * dy) / max(1, hypot(dx, dy))


def _driving(before, command):
    # Match the active-axis deadband used by the drill wrapper. A tiny
    # analog residual or holding boost on an empty tank cannot drive a carry.
    return abs(command.throttle) > .1 or (command.boost and before.me.boost > 0)


def _threat(frame):
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    d = frame.me.direction
    if d * vy >= -100:
        return False
    t = (5120 + d * y) / (-d * vy)
    return 0 <= t <= 3 and abs(x + t * vx) < 900 and z + t * (vz - 325 * t) < 600


class _Ground:
    def __init__(self, slot, skill, start, side, level):
        self.slot, self.skill, self.start = slot, skill, start
        self.side, self.level = side, level
        self.paid = self.used = self.path = self.held = self.slide = 0.
        self.pivot = None
        self.skid_time = 0.
        self.compact = True
        self.drifted = self.redirected = False
        self.slid = self.released_slide = False
        self.closed = self.contact = self.loaded = self.saving = False
        self.driving = 0.
        self.following = self.turn = 0.
        self.rebalanced = self.tracking = False
        self.pace_pedal = None
        self.pace_adjusted = False
        self.matched = 0
        self.boosting, self.burn_until = False, start.time
        self.burning = self.accelerated = False
        self.released = self.angle = None
        self.flick_impact = None
        self.goal_line_x = None
        self.hold_start = self.safe_since = self.last_touch = self.strike_at = None
        self.initial = max(1., dist(start.me.pos, start.ball))

    def _credit(self, quality, success=False):
        if not self.driving:
            return 0., False
        value = 1.2 if success else quality
        increment = max(0., value - self.paid)
        self.paid += increment
        self.closed |= success
        return increment, success

    def step(self, sim, before, after, command, done):
        if self.closed:
            return 0., False
        car, skill = after.me, self.skill
        dt = after.time - before.time
        if (not 0 < dt <= .068 or car.id != self.start.me.id or car.demolished
                or after.scores[1 - car.team] or any(sim.frame(i).touched
                for i in range(len(sim._cars)) if i != self.slot)):
            self.closed = True
            return 0., False
        self.closed = done
        possession = skill in ("control", "ground_dribble", "pacing", *FLICKS)
        driving = (_driving(before, command) or abs(command.steer) > .1 if possession
                   else command.throttle or command.steer or command.boost)
        if before.me.grounded and driving:
            self.driving += dt
        if before.me.grounded and command.steer:
            self.turn += dt * abs(car.angular[2])
        # The dribble starts with the ball above the hood. It can land before
        # a driver has pulsed the throttle twice. Check active inputs at the
        # end of the carry instead of discarding that initial catch.
        if (skill != "ground_dribble" and after.touched and not self.contact
                and self.driving < (.06 if skill in FLICKS else .12)):
            self.closed = True
            return 0., False
        first = after.touched and not self.contact
        if skill in ("control", "pacing") and not self.contact and self.turn:
            # A grazing hit can knock the ball back onto a straight driver's
            # line. Look for a real reduction in sideways slip *before* impact.
            approach = before if first else after
            self.tracking |= abs(approach.me.vel[0] - approach.velocity[0]) < .65 * abs(self.start.velocity[0])
        if first and skill in ("control", "pacing"):
            # An uncontrolled initial smash cannot be turned into success by
            # chasing the hit and eventually catching up to it.
            if (not self.tracking or
                    dist(before.me.vel[:2], before.velocity[:2]) > (450 if skill == "pacing" else 490)):
                self.closed = True
                return 0., False
        self.path += dist(before.me.pos, car.pos)
        if skill == "boost":
            # Picking up a pad while spending can hide use in the gauge delta.
            # Account for RocketSim's minimum burn even after a button release.
            if command.boost and not self.boosting:
                self.burn_until = before.time + rs.RLConst.BOOST_MIN_TIME
            self.boosting = command.boost
            burn = dt if command.boost else min(dt, max(0., self.burn_until - before.time))
            spent = min(before.me.boost, burn * rs.RLConst.BOOST_USED_PER_SECOND)
            self.used += max(before.me.boost - car.boost, spent)
            # A late tap, a pickup or drifting forward with no burn cannot
            # demonstrate the skill. Require acceleration toward the ball.
            self.burning = spent > 1.e-5
            if (self.burning and command.boost and before.me.grounded and car.grounded
                    and not after.touched and dist(before.me.pos, before.ball) > 300
                    and _aligned(before.me, before.ball) >= .95
                    and hypot(*car.vel[:2]) > hypot(*before.me.vel[:2]) + 20):
                self.accelerated = True
        self.contact |= after.touched
        gap = dist(car.pos, after.ball)
        progress = min(1., self.path / self.initial, max(0., 1. - (gap - 150) / self.initial))
        if skill in ("boost", "speed", "save", "direction", "placement", "pathing"):
            # Distance alone rewards driving straight past the target.
            progress *= min(1., self.turn / .12)
            if first and self.turn < .08:
                self.closed = True
                return 0., False
            if first and skill in ("direction", "placement", "save"):
                # A car spinning past the shot can get the same deflection
                # as an aimed touch. Check the approach before impact.
                approach = before.me
                pace = hypot(*approach.vel[:2])
                rolling = approach.vel[0] * cos(approach.yaw) + approach.vel[1] * sin(approach.yaw)
                if (abs(rolling) < .7 * pace or abs(_aligned(approach, before.ball)) < .4):
                    self.closed = True
                    return 0., False
        forward = car.direction * after.velocity[1]
        if possession:
            return self._possession(sim, before, after, command, progress)
        if skill in ("car_control", "powerslide"):
            if skill == "powerslide":
                self._slide(before, after, command, sim._cars[self.slot].get_state().handbrake_val)
            return self._turn(before, after, command, progress)
        if skill == "save":
            if first and _threat(before) and dist(after.velocity, before.velocity) > 550:
                self.saving = True
            safe = (self.saving and not _threat(after) and (forward > 300 or
                    (abs(after.ball[0]) > 1100 and after.ball[0] * after.velocity[0] > 0)))
            if not safe:
                self.safe_since = None
                return self._credit(.21 if self.saving else .10 * progress)
            if self.safe_since is None:
                self.safe_since = after.time
            return self._credit(.48, after.time - self.safe_since >= .38)
        if skill == "placement":
            if first:
                self.strike_at = after.time
            if after.touched and not first:
                self.closed = True
                return 0., False
            # The goal registers after the ball has crossed the line. A
            # diagonal shot can move to the requested side inside the net.
            y0, y1 = car.direction * before.ball[1], car.direction * after.ball[1]
            if self.contact and y0 < 5120 <= y1:
                self.goal_line_x = before.ball[0] + (after.ball[0] - before.ball[0]) * (5120 - y0) / (y1 - y0)
            if self.contact and after.scores[car.team]:
                placed = (self.goal_line_x is not None and self.side * self.goal_line_x >= 300
                          and self.side * after.ball[0] >= 300)
                return self._credit(.38, placed)
            if after.touched and forward > 750:
                aim = after.ball[0] + after.velocity[0] * (5120 - car.direction * after.ball[1]) / forward
                return self._credit(.45 if 300 <= self.side * aim < 810 else .18)
            return self._credit(.12 * progress)
        if skill == "boost":
            # Give feedback along the approach, even before the first fully
            # efficient interception. Saving boost without closing earns zero.
            deadline = 1.93 + .45 * self.level
            economy = min(1., max(0., (self.start.me.boost - self.used) / 19))
            timely = after.time - self.start.time <= deadline
            hit = after.touched and forward >= 600
            self.closed |= after.touched or not timely
            quality = (.08 + .27 * economy) * progress + (.17 * economy if hit else 0.)
            managed = self.accelerated and not self.burning and not command.boost
            return self._credit(quality, hit and timely and managed and self.used <= 13 and car.boost >= 18)
        if not after.touched:
            return self._credit(.12 * progress)
        # Judge the first intercept. Circling for another attempt can't undo a poor route.
        self.closed = True
        if skill == "direction":
            vx = self.side * after.velocity[0]
            return self._credit(.24 if forward > 400 else .12, forward > 750 and .32 * forward < vx < forward)
        if forward < 600:
            return self._credit(.14)
        if skill == "speed":
            # A stronger hit transfers more of our speed to the ball.
            # Measure the approach, before the collision slows the car.
            speed = hypot(*before.me.vel[:2])
            success = speed >= 1850 + 300 * self.level and after.time <= 1.58 + .2 * self.level
        else:
            direct = dist(self.start.me.pos, car.pos)
            success = direct >= .94 * self.path and after.time <= 2.12 + .52 * self.level
        return self._credit(.34, success)

    def _possession(self, sim, before, frame, command, progress):
        car, skill = frame.me, self.skill
        if not self.contact:
            return self._credit(.08 * progress)
        gap = dist(frame.ball[:2], car.pos[:2])
        carry = skill in ("ground_dribble", *FLICKS)
        controlled = (car.grounded and car.pos[2] < 45 and car.direction * car.vel[1] > 260
                      and gap < (98 if carry else 260) and frame.ball[2] < 215
                      and (not carry or frame.ball[2] >= 122)
                      and dist(frame.velocity[:2], car.vel[:2]) < (320 if carry else 450))
        if skill in FLICKS and self.loaded:
            if self.released is None and command.jump and before.me.grounded and not car.grounded:
                self.released = frame.time
                self.release_heading = before.me.yaw
            if self.released is not None:
                if car.grounded or frame.time - self.released > .85:
                    self.closed = True
                elif sim._cars[self.slot].get_state().has_flipped:
                    # Measure heading at the dodge, before the hit rotates the car.
                    if self.angle is None:
                        if not command.jump or not before.flip_available:
                            self.closed = True
                            return 0., False
                        turn = before.me.yaw - self.release_heading
                        self.angle = abs(atan2(sin(turn), cos(turn)))
                        # Six 15 Hz decisions are exactly 0.4 s, even if
                        # subtracting the two game clocks loses a final bit.
                        self.delay = round(frame.time - self.released, 12)
                    if frame.time - self.released - self.delay > .25:
                        self.closed = True
                        return 0., False
                    variant = (skill == "flick" or skill == "flick_45" and .51 <= self.angle < 1.05
                               or skill == "flick_90" and 1.31 <= self.angle <= 1.83
                               or skill == "delayed_flick" and self.delay >= .4)
                    if frame.touched:
                        self.flick_impact = (frame.velocity[2], frame.velocity[1] * car.direction,
                                             dist(frame.velocity, before.velocity))
                        launched = all(v > limit for v, limit in zip(self.flick_impact, FLICK_LAUNCH))
                        return self._credit(.65 if variant else .48, launched and variant)
                    return self._credit(.55 if variant else .48)
                elif gap < 100 and 80 < frame.ball[2] - car.pos[2] < 180:
                    # Give feedback while there is still time to choose the
                    # dodge. Turning under a lost ball earns no extra credit.
                    if skill == "delayed_flick":
                        readiness = min(1., (frame.time - self.released) / .4)
                    elif skill in ("flick_45", "flick_90"):
                        target = pi / 4 if skill == "flick_45" else pi / 2
                        turn = car.yaw - self.release_heading
                        angle = abs(atan2(sin(turn), cos(turn)))
                        readiness = max(0., 1. - abs(angle - target) / target)
                    else:
                        readiness = 0.
                    return self._credit(.48 + .06 * readiness)
                return self._credit(.48)
        if frame.touched:
            self.last_touch = frame.time
        if not controlled:
            self.held = 0.
            self.hold_start = None
            self.pace_pedal = None
            self.pace_adjusted = False
            self.matched = 0
            self.loaded = False
            self.following = 0.
            self.rebalanced = False
            return self._credit(.13)
        if self.hold_start is None:
            # Catching up with a ball that escaped earlier isn't a new
            # control sequence until the learner actually touches it again.
            if frame.time - self.last_touch > .14:
                return self._credit(.13)
            self.hold_start = frame.time, frame.ball[1]
        self.held = frame.time - self.hold_start[0]
        travel = (frame.ball[1] - self.hold_start[1]) * car.direction
        if self.held > 0 and _driving(before, command):
            self.following += frame.time - before.time
        if self.held >= .23 and frame.touched:
            self.rebalanced = True
        if skill in FLICKS:
            self.loaded |= self.held >= .19 and travel > 75 and self.following >= .06
            return self._credit(.37 if self.loaded else .17)
        if skill == "pacing":
            # Settle a fast approach without overrunning the ball or smashing it away.
            if frame.touched and dist(before.me.vel[:2], before.velocity[:2]) > 450:
                self.closed = True
                return self._credit(.12)
            # Require an actual pedal adjustment after a hard catch. A
            # perfectly matched touch needn't manufacture a speed error.
            slip = dist(car.vel[:2], frame.velocity[:2])
            self.matched = self.matched + 1 if slip <= PACE_SLIP else 0
            if self.held > 0:
                pedal = 1. if command.boost and before.me.boost > 0 else command.throttle
                if self.pace_pedal is None:
                    self.pace_pedal = pedal
                self.pace_adjusted |= abs(pedal-self.pace_pedal) > .1
            held = (self.held >= PACE_HOLD and travel > 165 and frame.time < 2.3
                    and self.following >= .12 and self.matched >= 2
                    and (self.pace_adjusted or self.matched > round(self.held*15)))
            return self._credit(.2 + .36 * min(1., self.held / .6), held)
        # Both distance and time must accrue in one unbroken controlled run.
        # Raise the target as the learner progresses, without changing the
        # entry standard or allowing a stationary balance to count.
        duration = .60 + .80 * self.level if carry else .45 + .55 * self.level
        distance = 320 + 400 * self.level if carry else 180 + 300 * self.level
        fraction = min(1., self.held / duration, max(0., travel / distance))
        fraction = min(fraction, self.following / .18)
        if carry and not self.rebalanced:
            fraction = min(fraction, .75)
        if skill == "control" and fraction >= 1.:
            # A glancing bump can stay close just long enough to pass even
            # while the ball is escaping laterally. Require a playable next touch.
            ahead = tuple((p - q) + .35 * (v - w) for p, q, v, w in
                          zip(frame.ball[:2], car.pos[:2], frame.velocity[:2], car.vel[:2]))
            if hypot(*ahead) > 260:
                fraction = .85
        return self._credit(.18 + .50 * fraction, fraction >= 1)

    def _slide(self, before, frame, command, brake):
        """Verify one on-ground handbrake pivot, independent of the impact."""
        old, car = before.me, frame.me
        loaded = brake > SLIDE_GRIP
        if self.slid:
            # Recover on the approach. A landing or release on impact is too late.
            self.released_slide = (not (command.handbrake or loaded) and car.grounded
                                   and (self.released_slide or not frame.touched))
            return
        # Measure the whole approach in the original travel direction. A
        # delayed handbrake cannot erase a wide arc already driven.
        start = self.start.me
        dx, dy = car.pos[0] - start.pos[0], car.pos[1] - start.pos[1]
        c, s = cos(start.yaw), sin(start.yaw)
        self.compact &= (abs(dx*c + dy*s) <= SLIDE_DEPTH and abs(dy*c - dx*s) <= SLIDE_WIDTH)
        # Neither the impact nor a jump can supply the required yaw or slip.
        if frame.touched or not (old.grounded and car.grounded) or not loaded:
            self.slide = self.skid_time = 0.
            self.drifted = False
            self.pivot = None
            return
        dt = frame.time - before.time
        if self.slide < SLIDE_HOLD:
            # Do not add disconnected taps or count a token press after
            # the turn is already complete. Initiate toward the target.
            if self.pivot is None:
                dx, dy = before.ball[0]-old.pos[0], before.ball[1]-old.pos[1]
                if _aligned(old, before.ball) >= .10:
                    return
                self.pivot = old.yaw
                self.entry_velocity = old.vel[:2]
                self.slide_sign = 1 if dy*cos(old.yaw) - dx*sin(old.yaw) > 0 else -1
            if (not command.handbrake or command.steer*self.slide_sign <= 0
                    or hypot(*old.vel[:2]) <= SLIDE_SPEED or car.angular[2]*self.slide_sign <= SLIDE_YAW):
                self.slide = self.skid_time = 0.
                self.pivot = None
                return
            self.slide += dt
        # Grip returns gradually in RocketSim. A quick handbrake turn can
        # reach peak sideslip AFTER button release while the brake is loaded.
        vx, vy = car.vel[:2]
        lateral = (vx*sin(car.yaw) - vy*cos(car.yaw)) * self.slide_sign
        slipping = lateral >= max(SLIDE_LATERAL, hypot(vx, vy)*SLIDE_SINE)
        self.skid_time = self.skid_time + dt if slipping else 0.
        # The strongest skid precedes the direction change. Both must occur
        # in one loss of grip, before the tires can drive a normal turn.
        self.drifted |= self.slide >= SLIDE_HOLD and self.skid_time >= SLIDE_HOLD
        if not self.drifted:
            return
        ex, ey = self.entry_velocity
        # A nonpositive dot product means travel has turned at least 90°.
        # Require substantial motion in the intended direction, not a stop,
        # a reverse or a spin with the nose pointing at the ball.
        self.redirected = (vx*c + vy*s <= 0 and vx*ex + vy*ey <= 0
                           and (vy*c - vx*s)*self.slide_sign >= SLIDE_SPEED
                           and (vy*ex - vx*ey)*self.slide_sign > 0
                           and cos(car.yaw-self.pivot) <= 0)
        self.slid = self.redirected and self.compact

    def _turn(self, before, frame, command, progress):
        car = frame.me
        aimed = _aligned(car, frame.ball)
        moving = car.vel[0] * cos(car.yaw) + car.vel[1] * sin(car.yaw)
        if self.skill == "powerslide":
            turned = cos(car.yaw - self.start.me.yaw) < .10
            valid = turned and self.released_slide and cos(car.yaw - self.pivot) < .10
        else:
            valid = True
        clean = valid and aimed > .90 and moving > 740 and car.grounded and abs(car.angular[2]) < 2.6
        if frame.touched:
            self.closed = True
            return self._credit(.4, clean and frame.time <= 2.8 and frame.velocity[1] * car.direction > 450)
        return self._credit(.15 * progress + (.22 if clean else 0.))
