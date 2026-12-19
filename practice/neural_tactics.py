"""Resource races, contested plays and defensive finishes in RocketSim."""
from math import atan2, cos, dist, hypot, pi, sin

import RocketSim as rs

from arena import Controls
from neural_trials import _car

SKILLS = ("boost_steal", "small_pads", "challenge", "corner_clear", "backboard_clear",
          "low_boost_save", "fake_challenge", "squishy_save", "air_bump", "pass_play")
DEMOS = SKILLS


def _steer(car, x, y):
    """Turn toward a point and unwind before the car swings past it."""
    dx, dy = x - car.pos[0], y - car.pos[1]
    c, s = cos(car.yaw), sin(car.yaw)
    error = atan2(c * dy - s * dx, c * dx + s * dy) - .068 * car.angular[2]
    return 1. if error > .04 else -1. if error < -.04 else 0.


def pass_controls(drill, sender, tick, launch, frame):
    """Verified example candidates must aim the release and time the run."""
    if sender:
        if drill.first is not None:
            return Controls()
        return Controls(1., _steer(frame.me, *frame.ball[:2]))
    return Controls(float(drill.first is not None and tick >= launch))


def demonstration(name, frame0, rng):
    """Short discrete-action candidates. Retain only physics-verified successes."""
    if name not in DEMOS:
        raise ValueError("Unknown tactical demonstration")
    jump = {"challenge": (7, 10), "backboard_clear": (3, 5), "air_bump": (3, 4),
            "squishy_save": (2, 3), "fake_challenge": (10, 13)}.get(name)
    start = rng.randint(*jump) if jump else -4
    # Try both a fast descent and a slower one. Timing depends on where
    # the approaching ball will meet the car, and only clean clears survive.
    descend_fast = name == "backboard_clear" and rng.random() < .7
    bank = name == "pass_play" and len(frame0.others) == 1
    def drive(frame):
        tick = round(frame.time * 15)
        me, d = frame.me, frame.me.direction
        x, y = frame.ball[:2]
        steer = 0.
        if name == "boost_steal":
            steer = _steer(me, 3072 if me.pos[0] > 0 else -3072, d * 4096)
        elif name == "small_pads":
            steer = _steer(me, 0., me.pos[1] + d * 700)
        elif name == "low_boost_save":
            # Close the lateral gap before the shot reaches the box.
            steer = _steer(me, x, me.pos[1] + d * 220)
        elif name in ("squishy_save", "backboard_clear"):
            # Steering toward the shot from the goal roof is reversed
            # relative to the same correction while descending the wall.
            if tick < 2:
                side = 1 if x > me.pos[0] else -1
                steer = side * d * (1 if name == "squishy_save" else -1)
        elif name == "corner_clear":
            steer = _steer(me, x, y - d * 140)
        elif name == "challenge" or name == "pass_play" and hypot(*frame.velocity) < 350:
            steer = _steer(me, x, y)
        brake = name == "fake_challenge" and 6 <= tick < 17
        boost = (descend_fast and tick < 8
                 or name == "corner_clear" and tick >= 7
                 or name == "air_bump" and tick < 16
                 or bank and 9 <= tick < 19)
        hold = 2 if name == "air_bump" else 3
        return Controls(-1. if brake else 1., steer, jump=start <= tick < start + hold, boost=boost)
    return [drive] * (58 if name == "small_pads" else 36)


def _pickup(arena, car, boost_pad, data):
    data.add((car.id, boost_pad.is_big, *boost_pad.get_pos().as_tuple()[:2]))


def _bump(arena, bumper, victim, is_demo, data):
    data.add((bumper.id, victim.id))


def _on_target(frame, d):
    vx, vy, vz = frame.velocity
    x, y, z = frame.ball
    if vy * d < 550:
        return False
    time = (5120 - d * y) / (vy * d)
    return (0 <= time < 2 and abs(x + vx * time) < 800
            and z + time * (vz - 325 * time) < 550)


class Drill:
    def __init__(self, slot, skill, level, size):
        self.slot, self.rival = slot, slot ^ 1
        self.skill, self.level, self.size = skill, level, size
        self.pickups, self.bumps = set(), set()
        self.success = self.failed = False
        self.progress = 0.
        self.first = self.other = self.cue = None
        self.rebound = self.retreated = self.launched = False
        self.braked = self.turned = False
        self.lined_up = False
        self.responded = set()

    def override(self, sim, controls, tick):
        if self.success or self.failed:
            return
        if self.skill in ("challenge", "boost_steal") and self.other is None:
            controls[self.rival] = Controls(1., boost=self.level > .6)
        elif self.skill == "fake_challenge" and self.other is None:
            # Commit the attacker to a heavy touch when the defender closes.
            frame = sim.frame(self.slot)
            me = frame.me
            if (self.cue is None and 620 < (frame.ball[1] - me.pos[1]) * me.direction < 1240
                    and abs(me.pos[0] - frame.ball[0]) < 240 and me.vel[1] * me.direction > 800):
                self.cue = frame.time
            controls[self.rival] = (Controls(1., boost=True) if self.cue is not None else Controls(.17))
        elif self.skill == "air_bump" and not self.bumps:
            # A goalkeeper holding the shot line until the challenge.
            controls[self.rival] = Controls()

    def _pads(self, me, rival, after):
        if self.skill == "boost_steal":
            px, py = self.pad
            if (me.id, True, px, py) in self.pickups:
                distance = hypot(rival.pos[0] - px, rival.pos[1] - py)
                approaching = ((px - rival.pos[0]) * rival.vel[0]
                               + (py - rival.pos[1]) * rival.vel[1]) > 0
                # Race through the pad with usable momentum. A rival
                # knocking us onto it or a backwards skid isn't a clean run.
                moving = cos(me.yaw) * me.vel[0] + sin(me.yaw) * me.vel[1]
                if (self.turned and distance < 1150 and approaching and not rival.demolished
                        and moving > 950 and not any(victim == me.id for _, victim in self.bumps)):
                    return 1.
                self.failed = True
            if (rival.id, True, px, py) in self.pickups or after.time > 2.:
                self.failed = True
            return 0.
        # Join the central route at the first pad ahead of the car. A long
        # diagonal drift can clip two later pads without ever making that turn.
        pads = {y * me.direction for who, big, x, y in self.pickups if who == me.id and not big and x == 0.}
        if any(big and who == me.id for who, big, _, _ in self.pickups):
            self.failed = True
        for index, waypoint in enumerate(self.route):
            if waypoint not in pads:
                if me.pos[1] * me.direction > waypoint + 180:
                    self.failed = True
                return .10 * index if self.turned else 0.
        if self.turned and me.vel[1] * me.direction > 600 and me.boost >= len(self.route) * 8:
            return 1.
        self.failed = True
        return 0.

    def _pass(self, before, after, hits, command):
        # A partner must be in the lane at release and make the next touch.
        # In solo practice bank a self-pass off the side wall and play it again.
        me, d = after.me, after.me.direction
        if self.first is None:
            if hits:
                self.failed = True
            if after.touched:
                if not self.turned or dist(before.velocity, after.velocity) < 520:
                    self.failed = True
                    return 0.
                self.first, self.origin = after.time, after.ball
                self.release = command
                self.read_bank = False
                vx, vy = after.velocity[:2]
                self.receivers = set()
                for car in after.others:
                    if car.team != me.team or car.demolished:
                        continue
                    dx, dy = car.pos[0] - after.ball[0], car.pos[1] - after.ball[1]
                    if dx * vx + dy * vy > .70 * hypot(dx, dy) * hypot(vx, vy):
                        self.receivers.add(car.id)
                if hypot(vx, vy) < 760 or (self.size > 1 and not self.receivers):
                    self.failed = True
                return .12
            return 0.
        age = after.time - self.first
        if age > 3.:
            self.failed = True
        if self.size == 1:
            if hits:
                self.failed = True
            # The second approach must involve a real adjustment after release.
            # An unchanged drive can otherwise bounce the ball back into the car.
            if not after.touched and before.me.grounded:
                self.read_bank |= ((command.boost != self.release.boost and before.me.boost > 0)
                                   or (not command.boost and abs(command.throttle - self.release.throttle) > .25)
                                   or (abs(command.steer - self.release.steer) > .25 and
                                       dist(before.me.vel, me.vel) > 40))
            # The curved lower side wall can redirect a bank upward
            # without reversing the horizontal velocity immediately.
            if (not after.touched and abs(before.ball[0]) > 3800
                    and before.ball[0] * before.velocity[0] > 0
                    and abs(before.velocity[0]) - abs(after.velocity[0]) > 350):
                self.rebound = True
            if after.touched:
                if self.rebound and self.read_bank and age > .30 and after.velocity[1] * d > 400:
                    return 1.
                self.failed = True
            return .25 if self.rebound else 0.
        if after.touched:
            self.failed = True
        if hits:
            if (len(hits) == 1 and hits <= self.receivers and age > .20
                    and dist(after.ball, self.origin) > 600):
                if hasattr(self, "outlet") and (not hits <= self.responded or d * after.velocity[1] < -250):
                    self.failed = True
                    return 0.
                return 1.
            self.failed = True
        return 0.

    def _aerial_bump(self, before, after, rival, hits):
        me, d = after.me, after.me.direction
        if hits:
            self.failed = True
        if self.first is None:
            if self.bumps:
                self.failed = True
            if (self.launched and after.touched and me.pos[2] > 150 and not me.grounded
                    and d * (after.velocity[1] - before.velocity[1]) > 350 and _on_target(after, d)):
                self.first = after.time
                return .15
            return .06 if self.launched and not me.grounded and me.pos[2] > 120 else 0.
        if self.other is None:
            if (me.id, rival.id) in self.bumps:
                # Require a contest in the shot lane, not contact after
                # the ball has already passed a stranded defender.
                if (not before.me.grounded and before.me.pos[2] > 55
                        and (before.ball[1] - rival.pos[1]) * d < 0
                        and abs(before.ball[0] - rival.pos[0]) < 275
                        and (rival.demolished or hypot(*rival.vel) > 300)
                        and after.time - self.first <= 1.5 and _on_target(before, d)):
                    self.other = after.time
                    return .30
                self.failed = True
        elif after.scores[me.team] and after.time - self.other < 1.6:
            return 1.
        return 0.

    def _defend(self, before, after, rival, hits, command):
        me, d = after.me, after.me.direction
        forward = d * after.velocity[1]
        if hits - {rival.id}:
            self.failed = True
        if rival.id in hits:
            self.other = after.time
        if self.skill == "challenge":
            if after.touched:
                self.first = after.time
            if self.first and self.other and abs(self.first - self.other) <= .20:
                if (self.turned and dist(me.pos, rival.pos) < 480 and forward > 300
                        and dist(me.pos, after.ball) < 390):
                    return 1.
                return .15
            if after.time > 2.:
                self.failed = True
            return 0.
        if self.skill == "fake_challenge":
            if self.cue is not None and self.other is None:
                self.braked |= command.throttle < -.25 or command.handbrake
                self.retreated |= self.braked and me.vel[1] * d < 120
            if after.touched:
                if (self.retreated and self.other and self.cue < self.other < after.time - .13
                        and d * before.velocity[1] < -600 and forward > 400):
                    return 1.
                self.failed = True
            return .20 if self.retreated and self.other else 0.
        if self.other:
            self.failed = True
        if self.skill in ("squishy_save", "backboard_clear") and not self.launched:
            # The launch must intercept an off-axis shot. A jump from the
            # spawn or just falling through the shot line cannot qualify.
            if (before.me.grounded and abs(command.steer) > .2
                    and (before.ball[0] - before.me.pos[0]) * me.vel[0] > 0 and abs(me.vel[0]) > 80):
                self.lined_up = True
            if not self.lined_up:
                return 0.
        if self.skill == "squishy_save":
            # Practice the exit from the inside goal ceiling. A passive
            # fall without launching from the inverted roof does not count.
            if (command.jump and before.me.pos[1] * d < -5120 and before.me.pos[2] > 580
                    and cos(before.me.roll) < -.75 and before.me.grounded and not me.grounded
                    and me.vel[2] < -190):
                self.launched = True
            if not self.launched:
                return 0.
        if self.skill == "backboard_clear":
            # Jump off the backboard while the shot is approaching. A ball
            # rebounding from the wall into a sliding car isn't a clearance.
            if (command.jump and before.me.grounded and not me.grounded
                    and before.me.pos[1] * d < -5060 and before.me.pos[2] > 750
                    and before.ball[1] * d < -4490 and me.vel[1] * d > 200):
                self.launched = True
            if not self.launched or d * before.velocity[1] >= 0:
                return 0.
        if self.skill == "low_boost_save" and any(p[0] == me.id for p in self.pickups):
            self.failed = True
        if self.skill == "corner_clear" and self.first is not None:
            # Verify the ball actually escaped up the same wing. A hard hit
            # that bounces straight into the box isn't a successful clear.
            if (after.touched or self.origin[0] * after.ball[0] <= 0 or abs(after.ball[0]) < 1600
                    or forward < 250):
                self.failed = True
            if after.time - self.first >= .33:
                moving = cos(me.yaw) * me.vel[0] + sin(me.yaw) * me.vel[1]
                if (after.ball[1] - self.origin[1]) * d > 220 and moving > 300 and abs(me.angular[2]) < 3.:
                    return 1.
                self.failed = True
            return .25
        if after.touched:
            x, y, z = before.ball
            if self.skill == "corner_clear":
                # Require a directed strike, not the rear of a spinning car
                # clipping a shot that then happens to roll up the wall.
                dx, dy = x - before.me.pos[0], y - before.me.pos[1]
                aim = cos(before.me.yaw) * dx + sin(before.me.yaw) * dy
                exit_x = after.ball[0] + .7 * after.velocity[0]
                if (self.turned and abs(x) > 2500 and y * d < -3400 and forward > 850
                        and aim > .45 * hypot(dx, dy) and abs(exit_x) > 1600 and exit_x * x > 0):
                    self.first, self.origin = after.time, after.ball
                    return .25
                self.failed = True
            elif self.skill == "backboard_clear":
                if y * d < -4660 and z > 680 and me.pos[2] > 520 and forward > 700:
                    return 1.
            elif self.skill == "low_boost_save":
                dx, dy = x - before.me.pos[0], y - before.me.pos[1]
                aim = cos(before.me.yaw) * dx + sin(before.me.yaw) * dy
                if self.turned and abs(aim) > .4 * hypot(dx, dy) and _on_target(before, -d) and forward > 400:
                    return 1.
                self.failed = True
            elif self.launched and _on_target(before, -d) and forward > 400:
                return 1.
        return .12 if self.launched else 0.

    def step(self, sim, before, after, command, done):
        if self.success or self.failed:
            return 0., self.success
        me, rival = after.me, sim.frame(self.rival).me
        if before.me.grounded and abs(command.steer) > .2 and abs(me.angular[2]) > .2:
            self.turned = True
        if self.skill == "air_bump" and command.jump and before.me.grounded and not me.grounded:
            self.launched = True
        if me.demolished or after.scores[1 - me.team]:
            self.failed = True
        if self.skill in ("boost_steal", "small_pads"):
            value = self._pads(me, rival, after)
        else:
            hits = {car.id for i, car in enumerate(sim._cars) if i != self.slot and sim.frame(i).touched}
            if self.skill == "pass_play":
                value = self._pass(before, after, hits, command)
            elif self.skill == "air_bump":
                value = self._aerial_bump(before, after, rival, hits)
            else:
                value = self._defend(before, after, rival, hits, command)
        self.success = not self.failed and value >= 1.
        if done or self.success or self.failed:
            if self.skill in ("boost_steal", "small_pads", "low_boost_save"):
                sim._arena.set_boost_pickup_callback(None)
            if self.skill in ("air_bump", "boost_steal"):
                sim._arena.set_car_bump_callback(None)
            if not self.success:
                self.failed = True
                return -max(.18, self.progress + .05), False
        previous = self.progress
        self.progress = 1.10 if self.success else max(previous, value)
        return self.progress - previous, self.success


def _team_start(sim, drill, rng):
    """A pass, a moving outlet and (in standard) a third player covering."""
    u, level = rng.uniform, drill.level
    slot, size = drill.slot, drill.size
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    x, y = u(-1400, 1400), d * u(-1100, 1100)
    # Give the passer time to turn onto the passing line. A head-on spawn
    # used to send a pass into a parked teammate without a single command.
    angle = d * (pi / 2 - side * u(0, .83) * level)
    dx, dy = cos(angle), sin(angle)
    gap = u(650, 750) + 310 * level
    lead = u(900, 1080) + 510 * level
    drift = u(-150, 150) * level
    speed = u(0, 280) * level
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, rs.RLConst.BALL_REST_Z),
                                           vel=rs.Vec(speed * dx, speed * dy, 0)))
    receiver = rng.choice([i for i in range(slot % 2, 2 * size, 2) if i != slot])
    # With limited boost, vary who has to conserve momentum or plan a pad.
    drill.low_boost = rng.random() < .08 + .47 * level
    low = rng.choice((slot, receiver)) if drill.low_boost else None
    aim_error = side * u(.28, .34) * (1 + .65 * level)
    sim._cars[slot].set_state(_car(x - gap * dx, y - gap * dy, 17, angle + aim_error,
                                   u(480, 660), u(0, 16) if low == slot else u(32, 85)))
    # Mix runs upfield with checking back toward the passer. A receiver
    # arriving head-on must slow down to avoid returning the ball to a rival.
    receive_angle = angle + u(-.85, .85) * level
    if level > 0 and rng.random() < .4:
        receive_angle += side * u(.78, 1.) * pi
    sim._cars[receiver].set_state(_car(x + lead * dx - dy * drift, y + lead * dy + dx * drift,
                                       17, receive_angle, u(160, 755) * level,
                                       u(0, 16) if low == receiver else u(32, 85)))
    drill.outlet = receiver
    # Similar approaches can represent a real intercept or a defender
    # turning away. Every car is free to change its plan after the reset.
    approach = (rng.choice(("cross", "cross", "chase", "turn"))
                if rng.random() < .06 + .89 * level else "deep")
    drill.pressured = approach in ("cross", "chase")
    if approach == "deep":
        rx, ry = -side * u(1500, 2100), d * u(2650, 3050)
        heading, pace = atan2(y - ry, x - rx), u(200, 570)
    elif approach == "chase":
        rx, ry = x - side * u(480, 850), y - d * u(1120, 1470)
        heading, pace = atan2(y - ry, x - rx), u(1300, 1820)
    else:
        rx, ry = x - side * u(950, 1680), y + d * u(390, 1050)
        heading = atan2(y + .55 * lead * dy - ry, x + .55 * lead * dx - rx)
        heading += pi if approach == "turn" else 0.
        pace = u(820, 1310) + 230 * level
    sim._cars[drill.rival].set_state(_car(rx, ry, 17, heading, pace, u(18, 74)))
    other = 0
    for i, car in enumerate(sim._cars):
        if i in (slot, drill.rival, receiver):
            continue
        if i % 2 == slot % 2:
            # Cover either centrally or wider on the opposite wing.
            cx, cy = rng.choice((u(-650, 650), -side * u(1350, 2200))), -d * u(3200, 3900)
        elif other == 0:
            cx, cy = u(-1350, 1350), d * u(3800, 4500)
            other += 1
        else:
            cx, cy = side * u(2550, 3150), d * u(1850, 3000)
        car.set_state(_car(cx, cy, 17, atan2(y - cy, x - cx), u(260, 900), u(10, 75)))
    sim._observe()


def reset(sim, size, slot, skill, rng, level, *, joint=False):
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != 2 * size
            or type(slot) is not int or not 0 <= slot < 2 * size
            or skill not in SKILLS or not 0 <= level <= 1
            or (joint and (size == 1 or skill != "pass_play"))):
        raise ValueError("Invalid tactical drill")
    sim._begin(False)
    drill = Drill(slot, skill, level, size)
    if joint:
        _team_start(sim, drill, rng)
        return drill
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    yaw, shift = d * pi / 2, side * rng.uniform(120, 420) * level
    # The default trajectory misses the target, even on introductory starts.
    lateral = side * 208 + .55 * shift
    x, y, z = rng.uniform(-500, 500), d * rng.uniform(-400, 400), rs.RLConst.BALL_REST_Z
    vx = vy = vz = 0.
    rival = _car(side * 1400, d * 2050, 17, -yaw, 520 + 400 * level, 50)
    receiver = None
    if skill in ("boost_steal", "small_pads", "low_boost_save"):
        sim._arena.set_boost_pickup_callback(_pickup, drill.pickups)
    if skill in ("air_bump", "boost_steal"):
        sim._arena.set_car_bump_callback(_bump, drill.bumps)
    if skill == "boost_steal":
        px, py = drill.pad = side * 3072, d * 4096
        learner = _car(px - side * rng.uniform(560 + 70 * level, 675), py - d * 1100, 17, yaw, 970, 15)
        rival = _car(px - side * (1630 - 250 * level), py, 17, 0 if side > 0 else pi, 620, 5)
        x, y = side * 1650, d * 3650
    elif skill == "small_pads":
        learner = _car(lateral + side * 60, -d * 3650, 17, yaw, 770, 6)
        small = (pad.get_pos() for pad in sim._arena.get_boost_pads() if not pad.is_big)
        center = sorted(d * p.y for p in small if p.x == 0 and d * p.y > d * learner.pos.y)
        drill.route = center[:3 if level > .5 else 2]
        x, y = side * 520, d * 1890
    elif skill in ("challenge", "fake_challenge"):
        bait = skill == "fake_challenge"
        learner = _car(x + (shift * .5 if bait else lateral + 40 * side),
                       y - d * (1640 if bait else 1020), 17, yaw, 880, 60)
        rival = _car(x, y + d * (1160 if bait else 960 + 100 * level), 17, -yaw,
                     520 + 240 * level if bait else 840, 60)
    elif skill == "corner_clear":
        x, y = side * rng.uniform(2720, 3050), -d * 3760
        vy = -d * (160 + 510 * level)
        learner = _car(x - side * rng.uniform(400 - 60 * level, 445), -d * 4780, 17, yaw, 620, 45)
    elif skill == "backboard_clear":
        x, y, z = side * rng.uniform(340, 900), -d * 4330, 1030 + level * 110
        vy = -d * (1250 + 370 * level)
        line = rng.choice((-1, 1)) * rng.uniform(115, 145 + 25 * level)
        learner = _car(x - line, -d * 5103, 1570 + level * 120, yaw, 590, 70, pitch=-pi / 2)
    elif skill in ("low_boost_save", "squishy_save"):
        x = side * (rng.uniform(455, 665) if skill == "low_boost_save" else rng.uniform(260, 520))
        if skill == "low_boost_save":
            y, vy = -d * rng.uniform(1650, 1810), -d * (1630 + 780 * level)
            vz = 280 * level
            learner = _car(x - side * rng.uniform(355, 425), -d * 4650, 17, yaw + d * side * .16,
                           250, rng.uniform(0, 9))
        else:
            y, vy, z, vz = -d * 3840, -d * (1650 + 440 * level), 420, 90
            line = rng.choice((-1, 1)) * rng.uniform(105, 160 + 32 * level)
            learner = _car(x - line, -d * 5670, 625, yaw, 1100, 50, roll=pi)
    elif skill == "air_bump":
        # A glancing touch can send the ball past the goalkeeper while
        # the attacking car continues into the defender's lane.
        x, y, z, vy, vz = -side * rng.uniform(200, 340), d * 3500, 300, d * 600, 300
        learner = _car(x - side * 65 - shift * .2, y - d * (950 + 100 * level), 17, yaw, 800, 85)
        rival = _car(x - side * 65, d * 4800, 17, -yaw, 0, 35)
    elif size == 1:
        x = side * (3800 - 550 * level)
        angle = atan2(d, side * 1.1)
        learner = _car(x - 650 * cos(angle) + shift, y - 650 * sin(angle), 17,
                       angle + .28 * d * side, 720, 85)
    else:
        learner = _car(x, y - d * 730, 17, yaw + side * (.32 + .23 * level), 640, 70)
        receiver = (slot + 2) % (size * 2)
        target = _car(x + shift, y + d * 1390, 17, yaw, 240, 40)
        sim._cars[receiver].set_state(target)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz)))
    sim._cars[slot].set_state(learner)
    sim._cars[drill.rival].set_state(rival)
    lanes = [iter((side, -side)), iter((-side, side))]
    for i, car in enumerate(sim._cars):
        if i in (slot, drill.rival, receiver):
            continue
        ally = i % 2 == slot % 2
        cx = next(lanes[i % 2]) * rng.uniform(1450, 1900)
        cy = d * (-1 if ally else 1) * rng.uniform(2990, 3400)
        car.set_state(_car(cx, cy, 17, atan2(y - cy, x - cx), 380 + 360 * level, 55))
    sim._observe()
    return drill
