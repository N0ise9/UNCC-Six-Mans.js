"""Single-seat tactical practice. Only opponents get scripted controls."""
from math import atan2, cos, dist, hypot, pi, sin

import RocketSim as rs

from arena import Controls
from neural_trials import _car

SKILLS = ("demo", "avoid_demo", "fake", "reaction", "trajectory", "positioning")
DEMOS = SKILLS


def demonstration(name, frame0, rng, *, variant=0):
    """Propose 15 Hz inputs for a fresh practice start, subject to replay verification."""
    me, ball = frame0.me, frame0.ball
    d = me.direction
    option = variant % 3
    if name == "demo":
        def intercept(frame):
            target = min((c for c in frame.others if c.team != frame.me.team),
                         key=lambda c: dist(frame.me.pos, c.pos))
            lead = min(.45, dist(frame.me.pos, target.pos) / (1800, 1450, 2200)[option])
            dx = target.pos[0] - frame.me.pos[0] + lead * target.vel[0]
            dy = target.pos[1] - frame.me.pos[1] + lead * target.vel[1]
            turn = _aim(frame.me, dx, dy) - .07 * frame.me.angular[2]
            return Controls(1., steer=1. if turn > .04 else -1. if turn < -.04 else 0., boost=True)
        return [intercept] * 26
    if name == "avoid_demo":
        # A short hop clears a ground demo without hanging in the air while
        # another car takes the ball. Start the return turn as the rival passes.
        pursuer = min((c for c in frame0.others if c.team != me.team),
                      key=lambda c: dist(c.pos, me.pos))
        def evade(frame):
            car = frame.me
            rival = next(c for c in frame.others if c.id == pursuer.id)
            gap = (car.pos[1] - rival.pos[1]) * d
            closing = (rival.vel[1] - car.vel[1]) * d
            if gap > 0:
                leap = gap < closing * (.38, .34, .42)[option]
                return Controls(float(leap), jump=leap and car.grounded)
            error = _aim(car, frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1])
            if not car.grounded:
                yaw = ((.55, .67, .45)[option]*error - .20*car.angular[2])/.30
                return Controls(1., yaw=max(-1., min(1., yaw)))
            steer = (error - .035*car.angular[2])/.15
            return Controls(1., steer=max(-1., min(1., steer)))
        return [evade] * 52
    if name == "fake":
        # An offset approach must sell a credible shot. Brake at closing
        # distance, then play underneath the airborne challenger.
        brake = None
        def sell(frame):
            nonlocal brake
            car = frame.me
            dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
            if brake is None and dy*d < (375, 360, 395)[option]:
                brake = frame.time
            turn = _aim(car, dx, dy) - .068 * car.angular[2]
            steer = int(turn > .04) - int(turn < -.04) if dy*d > 245 else 0
            return Controls(-1. if brake is not None and frame.time - brake < .19 else 1., steer)
        return [sell] * 30
    if name == "reaction":
        rival = min((c for c in frame0.others if c.team != me.team), key=lambda c: dist(c.pos, ball))
        # Shade toward the likely exit, then wait for the actual deflection.
        # A change in opponent speed must not start the reaction clock early.
        shade = d if rival.pos[0] > ball[0] else -d
        prepare = .10 if abs(rival.vel[1]) > 980 else .04
        cue = None
        def respond(frame):
            nonlocal cue
            vx = frame.velocity[0]
            if cue is None:
                if abs(vx) < 320:
                    return Controls(1., shade if frame.time < prepare else 0.)
                cue = frame.time
            age = frame.time - cue
            jump = (.18, .25, .32)[option]
            return Controls(1., (-d if vx > 0 else d) if age < .45 else 0.,
                            jump=jump < age < jump + .20, boost=True)
        return [respond] * 40
    if name == "positioning":
        def cover(frame):
            car = frame.me
            x, y = frame.ball[:2]
            if option:
                # Enter the shooting lane from the goal side, then lead the
                # incoming ball once there is no more room to shadow it.
                depth = (y - car.pos[1])*d
                if depth > 850:
                    ahead = 250 if option == 1 else 350
                    x *= (5120 + d*car.pos[1] + ahead) / max(1., 5120 + d*y)
                    y = car.pos[1] + d*ahead
                else:
                    eta = depth / max(500., (car.vel[1] - frame.velocity[1])*d)
                    x += eta * frame.velocity[0]
                    y += .8 * eta * frame.velocity[1]
                turn = _aim(car, x - car.pos[0], y - car.pos[1]) - .068 * car.angular[2]
                return Controls(1., int(turn > .04) - int(turn < -.04), boost=frame.time < .25)
            dx = frame.ball[0] + .5 * frame.velocity[0] - frame.me.pos[0]
            dy = frame.ball[1] - frame.me.pos[1]
            lead = min(.45, abs(dy) / 2500)
            turn = _aim(frame.me, dx, dy + lead * frame.velocity[1]) - .07 * frame.me.angular[2]
            return Controls(1., steer=1. if turn > .04 else -1. if turn < -.04 else 0.)
        return [cover] * 35
    if name == "trajectory":
        from academy_rebound import demonstrate
        return demonstrate(frame0, option)
    raise ValueError("Unknown awareness demonstration")


def _demo(arena, bumper, victim, data):
    # The native event distinguishes the finisher from a teammate close by.
    data.append((bumper.id, victim.id))


def _aim(car, dx, dy):
    fx, fy = cos(car.yaw), sin(car.yaw)
    return atan2(fx * dy - fy * dx, fx * dx + fy * dy)


class Drill:
    def __init__(self, slot, skill, level):
        self.slot, self.rival = slot, slot ^ 1
        self.skill, self.level = skill, level
        self.demos = []
        self.success = self.failed = False
        self.progress = 0.
        self.cue = self.response = self.touch = None
        self.hold = 0.
        self.evaded = self.braked = self.turned = False

    def override(self, sim, controls, tick):
        """Drive one opponent during the setup. Other seats play normally."""
        if self.failed or self.success:
            return
        frame = sim.frame(self.slot)
        me, rival = frame.me, sim.frame(self.rival).me
        if self.skill == "demo":
            # A retreating defender in the passing lane.
            controls[self.rival] = Controls(throttle=.20 + .3 * self.level)
        elif self.skill == "avoid_demo":
            # Commit to the last line once too close to correct.
            dx, dy = me.pos[0] - rival.pos[0], me.pos[1] - rival.pos[1]
            # Follow through on a missed demo instead of instantly
            # switching to a ball chase before the learner can land.
            if dy * me.direction > -1450:
                angle = _aim(rival, dx + me.vel[0] * .2, dy)
                steer = max(-1., min(1., 2 * angle)) if dy * me.direction > 370 else 0.
                controls[self.rival] = Controls(1., steer=steer, boost=True)
        elif self.skill == "fake":
            # The defender tries to block a fast shot only on a convincing
            # approach. The learner can brake and play underneath the jump.
            depth = (frame.ball[1] - me.pos[1]) * me.direction
            if (self.cue is None and 190 < depth < 440 - 60 * self.level
                    and abs(me.pos[0] - frame.ball[0]) < 130
                    and me.vel[1] * me.direction > 780
                    and (rival.pos[1] - frame.ball[1]) * me.direction > 470):
                self.cue = frame.time
                self.speed = me.vel[1] * me.direction
            if self.cue is None:
                controls[self.rival] = Controls()
            elif frame.time - self.cue < .93:
                controls[self.rival] = Controls(1., jump=frame.time - self.cue < .19)
        elif self.skill == "reaction" and self.cue is None:
            controls[self.rival] = Controls(1.)

    def _avoid_demo(self, sim, before, after, command, rival):
        me, d = after.me, after.me.direction
        gap = d * (me.pos[1] - rival.pos[1])
        closing = d * (rival.vel[1] - me.vel[1])
        lateral = me.pos[0] - rival.pos[0]
        if rival.demolished or sim._cars[self.rival].get_state().car_contact_id == me.id:
            self.failed = True
            return 0.
        if self.cue is None and closing > 800 and 0 < gap < closing * .9:
            miss = lateral + (me.vel[0] - rival.vel[0]) * gap / closing
            if abs(miss) < 85 and rival.vel[1] * d > 2180 and me.grounded:
                self.cue = after.time
                self.threat_x = lateral
                self.line = me.pos[0]
                return 0.
        if self.cue is None:
            return 0.
        if self.response is None:
            # Credit a timely departure from an actual collision course.
            # A jump far in advance followed by an airborne flip is not a reaction.
            if 0 < gap < .55 * closing:
                self.evaded |= ((command.jump and before.me.grounded and not me.grounded)
                                or (abs(command.steer) > .25 and abs(me.vel[0]) > 100))
            if after.time - self.cue > 1.4:
                self.failed = True
            elif (self.evaded and gap < -110 and rival.vel[1] * d > 2100 and
                  (me.pos[2] > 75 or abs(lateral) > 100 and abs(lateral - self.threat_x) > 80)):
                self.response = after.time
            return 0.
        # The ball starts off the collision line. Require a controlled
        # return toward the live play, even if the pursuer moved the ball.
        if after.time - self.response > 1.9:
            self.failed = True
            return 0.
        dx, dy = after.ball[0] - me.pos[0], after.ball[1] - me.pos[1]
        toward = (dx * me.vel[0] + dy * me.vel[1]) / max(1., hypot(dx, dy))
        # Check the actual escape velocity. Pointing the nose toward the
        # ball during a skid does not establish a viable return to play.
        miss = abs(dx * me.vel[1] - dy * me.vel[0]) / max(1., hypot(*me.vel[:2]))
        if (me.grounded and me.pos[2] < 45 and toward > 400 and self.turned and miss < 130
                and abs(me.angular[2]) < 1.5 and abs(me.pos[0] - self.line) > 90 and abs(_aim(me, dx, dy)) < .35
                and dist(me.pos, after.ball) < 1300 and after.time - self.response > .2):
            return 1.
        return .25

    def _fake(self, sim, before, after, command, rival):
        me, d = after.me, after.me.direction
        if rival.demolished or (after.touched and self.response is None):
            self.failed = True
        if self.cue is None or self.failed:
            return 0.
        if after.time - self.cue > 1.6:
            self.failed = True
        if self.response is None:
            self.braked |= command.throttle < -.25 or command.handbrake
            if self.braked and me.vel[1] * d < self.speed - 260 and not rival.grounded:
                self.response = after.time
            return .10
        if (after.touched and rival.pos[2] > 160 and after.velocity[1] * d > 450
                and (before.ball[1] - rival.pos[1]) * d < 0):
            self.touch = after.time
        if self.touch is None:
            return .18
        if ((after.ball[1] - rival.pos[1]) * d > 160 and after.velocity[1] * d > 450
                and dist(me.pos, after.ball) < 850):
            return 1.
        return .30

    def _reaction(self, sim, before, after, command, rival):
        if self.cue is None:
            # Start the clock from the actual deflection, excluding the
            # learner's command that was already in flight at impact.
            if after.touched:
                self.failed = True
            elif sim.frame(self.rival).touched and abs(after.velocity[0] - before.velocity[0]) > 320:
                self.cue, self.steer = after.time, command.steer
                self.cue_vx = after.me.vel[0]
                self.side = 1 if after.velocity[0] > 0 else -1
            return 0.
        me, d = after.me, after.me.direction
        age = after.time - self.cue
        if self.response is None:
            if age > .60 - .26 * self.level:
                self.failed = True
                return 0.
            toward = -d * self.side
            if command.steer * toward > .25 and (command.steer - self.steer) * toward > .25:
                self.response = after.time
            return 0.
        if age > 2.6:
            self.failed = True
        if after.touched:
            if after.velocity[1] * d > 100 and self.side * (before.me.vel[0] - self.cue_vx) > 90:
                return 1.
            self.failed = True
        return .15 if me.vel[0] * after.velocity[0] > 80000 else 0.

    def _trajectory(self, sim, before, after, command, rival):
        side = 1 if before.ball[0] > 0 else -1
        if self.cue is None:
            if after.touched:
                self.failed = True
            elif (abs(before.ball[0]) > 3800 and before.velocity[0] * side > 500
                  and after.velocity[0] * side < -300):
                # Require movement into the rebound lane before it reverses.
                if not self.turned or before.me.vel[0] * side < 100:
                    self.failed = True
                self.cue = after.time
            return 0.
        if after.time - self.cue > 2.3 or (side * after.velocity[0] > 0 and not after.touched):
            self.failed = True
        if after.touched and after.velocity[1] * after.me.direction > 350:
            return 1.
        target = tuple(a + .5 * b for a, b in zip(after.ball[:2], after.velocity[:2]))
        return .2 * max(0., 1 - dist(target, after.me.pos[:2]) / 1600)

    def _positioning(self, sim, before, after, command, rival):
        # Shadow a developing attack between the ball and our goal, clear
        # of teammates. Turn the cover into a forward clearance.
        me, d = after.me, after.me.direction
        depth = (after.ball[1] - me.pos[1]) * d
        lane = after.ball[0] * (5120 + me.pos[1] * d) / max(1., 5120 + after.ball[1] * d)
        if self.cue is None:
            # A small steering tap does not establish cover. Move into
            # the shooting lane from the assigned off-line starting point.
            correction = abs(self.line - lane) - abs(me.pos[0] - lane)
            if (self.turned and correction > 100 and 680 < depth < 2750
                    and abs(me.pos[0] - lane) < 450 - 75 * self.level
                    and me.grounded and me.vel[1] * d > 180
                    and all(c.team != me.team or c.demolished or dist(me.pos, c.pos) > 650
                            for c in after.others)):
                self.hold += after.time - before.time
                if self.hold >= .4:
                    self.cue = after.time
            else:
                self.hold = 0.
            return .2 * min(1., self.hold / .4)
        if depth < -180 or after.time - self.cue > 2.3:
            self.failed = True
        if after.touched and after.velocity[1] * d > 500:
            return 1.
        return .2

    def step(self, sim, before, after, command, done):
        if self.success or self.failed:
            return 0., self.success
        value = 0.
        rival = sim.frame(self.rival).me
        if before.me.grounded and abs(command.steer) > .2 and abs(after.me.angular[2]) > .2:
            self.turned = True
        if after.me.demolished or after.scores[1 - after.me.team]:
            self.failed = True
        elif self.skill == "demo":
            self.success = self.turned and after.time <= 2.2 and (after.me.id, rival.id) in self.demos
            self.failed = rival.demolished and not self.success
            if after.time > 2.2:
                self.failed = True
            if not self.failed and not self.success:
                gap = dist(after.me.pos, rival.pos)
                if self.turned and hypot(*after.me.vel) >= 2180:
                    value = .20 * max(0., 1 - gap / 1100)
        else:
            # A teammate or another opponent changing the setup invalidates
            # an unassisted read. The cue in reaction is itself a rival hit.
            if self.skill in ("trajectory", "fake", "reaction", "positioning"):
                for i in range(len(sim._cars)):
                    if i != self.slot and sim.frame(i).touched:
                        if not (self.skill == "reaction" and i == self.rival and self.cue is None):
                            self.failed = True
            value = getattr(self, "_" + self.skill)(sim, before, after, command, rival)
            self.success = not self.failed and value >= 1.
        if self.skill == "demo" and (done or self.failed or self.success):
            sim._arena.set_car_demo_callback(None)
        if self.failed or (done and not self.success):
            self.failed = True
            return -max(.18, self.progress + .05), False
        # Only pay for new progress. Prevent farming the same near miss.
        previous = self.progress
        if self.success:
            # Among useful clears, prefer a faster change of direction.
            latency = self.response - self.cue if self.skill == "reaction" else 0.
            self.progress = 1.10 - .35 * latency
        else:
            self.progress = max(previous, value)
        return self.progress - previous, self.success


def reset(sim, size, slot, skill, rng, level, *, academy=False):
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != 2 * size
            or type(slot) is not int or not 0 <= slot < 2 * size
            or skill not in SKILLS or not 0 <= level <= 1):
        raise ValueError("Invalid awareness drill")
    sim._begin(False)
    drill = Drill(slot, skill, level)
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    yaw = d * pi / 2
    x, y = rng.uniform(-700, 700), d * rng.uniform(-550, 550)
    z = rs.RLConst.BALL_REST_Z
    vx, vy, vz = 0., 0., 0.
    boost = rng.uniform(75 - 45 * level, 100)
    if skill in ("demo", "avoid_demo"):
        if skill == "demo":
            gap = 1050 + 460 * level
            speed, offset = 1650 - 380 * level, side * (rng.uniform(280, 365) + level * rng.uniform(130, 315))
            sim._arena.set_car_demo_callback(_demo, drill.demos)
        else:
            gap = rng.uniform(1150, 1700) - 380 * level
            speed, offset = 2230, side * rng.uniform(0, 50)
        attacker = _car(x + offset, y - d * gap, 17, yaw, speed, 100)
        # A defender crossing the lane calls for leading the target.
        # Vary that velocity independently of the initial chase distance.
        heading = yaw + d * side * rng.uniform(.20, .42) if skill == "demo" else yaw
        target = _car(x, y, 17, heading, rng.uniform(510, 690), boost)
        learner, rival = (attacker, target) if skill == "demo" else (target, attacker)
        x, y = x + side * (440 + 320 * level), y + d * 1900
    elif skill == "fake":
        # Keep the lateral cut and defender pressure. Academy starts below
        # the 780 uu/s commitment speed so the player has to accelerate
        # into the fake and still has room to brake before striking.
        approach = rng.uniform(620, 790) + (40 * level if academy else 0.)
        learner = _car(x + side * level * 160, y - d * approach,
                       17, yaw, 700 + (40 if academy else 240) * level, boost)
        rival = _car(x, y + d * (950 - 140 * level), 17, -yaw, 380, 60)
    elif skill == "reaction":
        learner = _car(x, y - d * 1800, 17, yaw, 310, boost)
        rival = _car(x + side * (66 + 23 * level), y + d * rng.uniform(490, 790),
                     17, -yaw, 710 + 500 * level, 60)
    elif skill == "trajectory":
        x, z = side * rng.uniform(3130, 3350), 320 + 200 * level
        vx, vy, vz = side * (1350 + level * 500), -d * (800 + 470 * level), 100 * level
        learner = _car(side * (2550 - 450 * level), y - d * 2180, 17, yaw, 760, boost)
        rival = _car(side * 1250, y + d * 2100, 17, -yaw, 540, 60)
    else:
        x, y = side * rng.uniform(400, 950), -d * rng.uniform(200, 800)
        vx, vy = -x * rng.uniform(.13, .25), -d * (710 + 480 * level)
        drill.line = x * .44 - side * rng.uniform(350, 480)
        yaw += d * side * rng.uniform(.04, .35)
        learner = _car(drill.line, y - d * 2900, 17, yaw, 440, boost)
        # Leave room to establish cover before the chaser can change the
        # original shot. A second attack invalidates this unassisted read.
        rival = _car(x, y + d * (2860 - 280 * level), 17, -d * pi / 2, 620 + level * 450, 60)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz)))
    sim._cars[slot].set_state(learner)
    sim._cars[drill.rival].set_state(rival)
    lanes = [iter((side, -side)), iter((-side, side))]
    for i, car in enumerate(sim._cars):
        if i in (slot, drill.rival):
            continue
        ally = i % 2 == slot % 2
        cx = next(lanes[i % 2]) * rng.uniform(1950, 2650)
        cy = d * (-1 if ally else 1) * rng.uniform(3750, 4100)
        if academy and skill == "avoid_demo" and not ally and cx*side > 0:
            # On the ball side a second attacker could clear the ball
            # before even the shortest hop landed. Start that car on a
            # wide chase from behind. Keep the actual pursuer unchanged.
            cx = side * rng.uniform(2900, 3250)
            cy = -d * rng.uniform(1650, 2200)
        car.set_state(_car(cx, cy, 17, atan2(y - cy, x - cx), 300 + 540 * level, 55))
    sim._observe()
    return drill
