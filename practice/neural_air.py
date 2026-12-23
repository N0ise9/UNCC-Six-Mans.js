"""Aerial chains. Score only events observed during one uninterrupted flight."""
from math import asin, atan2, cos, dist, hypot, pi, remainder, sin, tau

import RocketSim as rs

from arena import Controls


_TOUCHES = {"double_touch": 2, "triple_touch": 3, "quad_touch": 4}
SKILLS = ("air_dribble", "flip_reset", *_TOUCHES, "backboard")
DEMOS = SKILLS


class Approach:
    """Track the turn onto an impact line before the collision can rotate the car."""
    def __init__(self, heading):
        self.heading = heading
        self.gain = self.initial = 0.
        self.aligned = self.turning = False

    def correct(self, before, after, command):
        if after.touched:
            return 0.
        old = remainder(self.heading - before.me.yaw, tau)
        error = abs(remainder(self.heading - after.me.yaw, tau))
        if before.time == 0:
            self.initial = abs(old)
        steer = command.steer if before.me.grounded else command.yaw
        if steer * old > 0:
            self.gain += max(0., abs(old) - error)
            # Alternating controls can accumulate a tiny same-direction
            # drift without ever committing to an actual turn.
            self.turning |= abs(remainder(after.me.yaw - before.me.yaw, tau)) > .04
        # Count only improvement from the actual starting angle. Drifting
        # off line and back, or tapping roll on an inbound car, earns nothing.
        made = min(self.gain, max(0., self.initial - error))
        self.aligned = self.turning and made >= .065 and error < .16
        return .08 * min(1., made / .12)

    def turn(self, car):
        return 1 if remainder(self.heading - car.yaw, tau) > 0 else -1


def off_axis(rotation, angle):
    """Yaw about the car's up axis even when diving or pitching up."""
    c, s = cos(angle), sin(angle)
    axes = tuple(zip(rotation.forward.as_tuple(), rotation.right.as_tuple()))
    return rs.RotMat(rs.Vec(*(a*c + b*s for a, b in axes)),
                     rs.Vec(*(b*c - a*s for a, b in axes)), rotation.up)


def _roll_rate(car):
    wx, wy, wz = car.angular
    return (wx * cos(car.yaw) + wy * sin(car.yaw)) * cos(car.pitch) + wz * sin(car.pitch)


def controlled_exit(car, command):
    """Recover the dodge without spinning out through wheel separation."""
    # Positive local roll input accelerates negative angular velocity.
    # Let the car coast or use counter-roll to check the rotation.
    return hypot(*car.angular) < 3.6 and command.roll * _roll_rate(car) >= 0.


def _clip(axis):
    return max(-1., min(1., axis))


def wheel_aim(frame, *, wall=False, trim=0.):
    """Meet the ball with the axle midpoint and brake the roll before contact."""
    m = frame.me
    spin = _roll_rate(m)
    if frame.flip_available or m.grounded:
        return Controls(roll=_clip(.25 * spin))
    x, y, z = (b - a for a, b in zip(m.pos, frame.ball))
    c, s = cos(m.yaw), sin(m.yaw)
    wx, wy, wz = m.angular
    if wall:
        # A pancake puts the wheels against the side of the ball. Aim
        # along the wall while correcting the height difference with roll.
        side = 1 if m.pos[0] > 0 else -1
        roll = side * m.direction * (pi/2 + atan2(z, 110.) + trim)
        yaw = m.direction * pi/2 + side * atan2(y - m.direction * 8.75, 110.)
        turn = _clip(4 * (remainder(yaw - m.yaw, tau) - .16 * wz))
        tilt = 0.
    else:
        # During free flight both bodies fall together. Project lateral
        # drift to wheel height before banking under the ball.
        vx, vy, vz = (b - a for a, b in zip(m.vel, frame.velocity))
        eta = max(0., (z - 112.) / max(1., -vz))
        x, y = x + vx*eta, y + vy*eta
        roll = pi + atan2(c*y - s*x, 110.)
        pitch = trim - atan2(c*x + s*y - 8.75, 110.)
        tilt = _clip(4 * (pitch - m.pitch - .16 * (wx*s - wy*c)))
        turn = 0.
    bank = _clip(5 * (remainder(roll - m.roll, tau) + .09 * spin))
    a, b = cos(m.roll), sin(m.roll)
    return Controls(roll=bank if abs(bank) >= .08 else 0.,
                    pitch=a*tilt + b*turn, yaw=a*turn - b*tilt)


def line_up(frame, heading, controls):
    # Quantized yaw to face the intercept, then brake the rotation. The
    # demonstration must still produce the right trajectory in RocketSim.
    turn = Approach(heading).turn(frame.me)
    return [Controls(yaw=turn if i < 2 else -turn, boost=control.boost) if i < 4 else control
            for i, control in enumerate(controls)]


def _run_up(state, *, ball=False):
    """Start four decisions earlier in flight so there is time to steer."""
    t = 4 / 15
    x, y, z = state.pos.as_tuple()
    vx, vy, vz = state.vel.as_tuple()
    # Undo the free-flight gravity steps. The ball also has drag.
    if ball:
        k = .97 ** (1 / 120)
        decay = k ** 32
        terminal = -650 / (120 * (1 - k))
        scale = k * (1 - decay) / ((1 - k) * 120)
        vx, vy, vz = vx / decay, vy / decay, (vz - terminal) / decay + terminal
        z -= terminal * t + (vz - terminal) * scale
    else:
        scale = t
        vz += 650 * t
        z -= vz * t - 325 * t * (t + 1 / 120)
    state.vel = rs.Vec(vx, vy, vz)
    state.pos = rs.Vec(x - vx * scale, y - vy * scale, z)


def reset(sim, size, slot, skill, rng, level):
    """Start out of contact, already in flight, with both jumps spent."""
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != size * 2
            or type(slot) is not int or not 0 <= slot < size * 2
            or skill not in SKILLS or not 0 <= level <= 1):
        raise ValueError("Invalid airborne drill")
    sim._begin(False)
    d = 1 if slot % 2 == 0 else -1
    u = rng.uniform
    x = u(-1, 1) * (450 + 880 * level)
    vx = u(-1, 1) * (55 + 310 * level)
    shift = u(-1, 1) * (30 + 330 * level)
    yaw = d * pi / 2 + u(-1, 1) * (.06 + .4 * level)
    side = 1 if yaw > d * pi / 2 else -1
    roll = u(-.45, .45) * level
    if skill == "backboard":
        # Pass above the crossbar. Approach from underneath or alongside
        # the return path. The learner must wait for a real wall bounce.
        y, z = u(3850, 4150), u(925, 1210)
        vy, vz = u(1720, 2100) + 350 * level, u(90, 230)
        gap, rise = u(580, 780) + 380 * level, u(-90, 50) + 280 * level
        speed, climb, pitch = u(1000, 1290), u(140, 300), u(-.3, .1)
    elif skill == "flip_reset":
        y, z = u(50, 1500), u(770, 1100)
        vy, vz = u(500, 810), u(150, 390)
        gap, rise = u(6, 25), u(220, 270) + 200 * level
        speed, climb = vy + u(-100, 100) * level, vz + u(340, 480)
        # Progress from nearly wheels-up to requiring an air roll.
        shift *= .48
        roll = pi + rng.choice((-1, 1)) * (u(.95, 1.16) + u(.85, 1.9) * level)
        pitch = u(-1, 1) * (.06 + .45 * level)
    elif rng.random() < .6 * (1 - level):
        # Practise boost timing before adding a lateral correction. Start
        # farther from the board for each extra touch. The same separation,
        # wall reversal and finish checks apply on both sets of starts.
        vx = shift = roll = 0.
        yaw = d * pi / 2
        if skill == "double_touch":
            y, z = u(3558, 3570), u(725, 785)
            gap, rise, pitch = 257, 88, .083
            vy, vz, speed, climb = 576, 257, 1088, 446
        else:
            gap, rise = 246, 93
            vy, vz, speed, climb = 815, 230, 1236, 261
            if skill == "triple_touch":
                y, z, pitch = u(2864, 2876), u(880, 930), .31
            elif skill == "quad_touch":
                y, z, pitch = u(2220, 2320), u(1030, 1130), .273
            else:
                y, z, pitch = u(-800, 550), u(620, 1100), .265
    else:
        carry = skill == "air_dribble"
        y = u(-500, 500) if carry else u(2100, 2550) - 540 * (_TOUCHES[skill] - 2)
        z = (u(550, 820) if carry else u(740, 940)) + 250 * level
        vy, vz = u(510, 770), u(260, 430)
        gap, rise = u(235, 270) + 310 * level, u(104, 129) + 145 * level
        speed = vy + (u(265, 370) if carry else u(430, 650))
        climb, pitch = vz + 90, u(.34, .62)
    ball = rs.BallState(pos=rs.Vec(x, d * y, z), vel=rs.Vec(vx, d * vy, vz))
    car = rs.CarState(
        pos=rs.Vec(x + shift, d * (y - gap), z - rise),
        vel=rs.Vec(vx * (1 - level), d * speed, climb),
        rot_mat=rs.Angle(yaw=yaw, pitch=pitch, roll=roll).as_rot_mat(),
        boost=u(90 - level * 38, 100), is_on_ground=False, wheels_with_contact=(False,) * 4,
        has_jumped=True, has_double_jumped=True)
    drill = _Flight(slot, skill)
    if skill != "flip_reset":
        if skill != "backboard":
            _run_up(car)
            _run_up(ball, ball=True)
        heading = atan2(d * speed, vx * (1 - level) - shift)
        drill.approach = Approach(heading)
        facing = rs.Angle(yaw=heading, pitch=pitch, roll=roll).as_rot_mat()
        car.rot_mat = off_axis(facing, side * (.162 + .26 * level))
    sim._arena.ball.set_state(ball)
    sim._cars[slot].set_state(car)
    allies, rivals = iter((-1, 1)), iter((0, -1, 1))
    for i, car in enumerate(sim._cars):
        if i == slot:
            continue
        ally = i % 2 == slot % 2
        cx = next(allies if ally else rivals) * 2300 + u(-250, 250)
        cy = d * (u(-3200, -2100) if ally else u(3850, 4490) - 700 * level)
        facing = atan2(d * y - cy, x - cx)
        car.set_state(rs.CarState(pos=rs.Vec(cx, cy, 17), boost=u(25, 85),
                                  rot_mat=rs.Angle(yaw=facing).as_rot_mat()))
    sim._observe()
    return drill


def _read_board(frame, variant):
    """Estimate the rebound meeting point, climb above it, then pitch down."""
    car = frame.me
    dx, dy, dz = (b - p for b, p in zip(frame.ball, car.pos))
    vx, vy, vz = frame.velocity
    ax, ay, az = car.vel
    d = car.direction
    # The incoming ball returns at roughly 60% of its original normal
    # speed. Solve for time to close under boost, allowing for the hitbox.
    wall = (5025 - d * frame.ball[1]) / max(1., abs(vy))
    distance = max(1., abs(dy) + 1.6 * wall * abs(vy) - 125)
    closing = abs(ay) + .6 * abs(vy)
    eta = ((closing**2 + 2000 * distance)**.5 - closing) / 1000
    reach = max(1., 500 * eta**2)
    height, turn = ((100., .4), (80., .33))[variant % 2]
    rise = dz + (vz - az)*eta + height + .3*(650*wall - vz)*(eta - wall)
    pitch = 1.45 * asin(min(.95, max(-.4, rise / reach))) - .45*car.pitch
    cross = dx + (vx - ax)*eta + frame.ball[0]*.04
    intercept = d*pi/2 - asin(max(-.8, min(.8, d * cross / reach)))
    heading = atan2(ay, ax + dx)

    def pursue(now):
        me = now.me
        wx, wy, wz = me.angular
        rate = wx*sin(me.yaw) - wy*cos(me.yaw)
        target = intercept if now.time < wall - .25 else heading
        error = remainder(target - me.yaw, tau) - .12*wz
        tilt = (pitch if now.time < eta - turn else -.12) - me.pitch - .12*rate
        a, b = cos(me.roll), sin(me.roll)
        def axis(value):
            return int(value > .035) - int(value < -.035)
        return Controls(boost=True, pitch=axis(a*tilt + b*error), yaw=axis(a*error - b*tilt))

    return [pursue] * 26


def _chain_approach(name, frame, variant):
    """Turn toward the projected ball lane, check spin and time the pursuit."""
    me = frame.me
    # Project lateral separation six decisions ahead. Aim to close the
    # remaining offset over the next second, turning about the car's up axis.
    drift = frame.ball[0] - me.pos[0] + (frame.velocity[0] - me.vel[0]) * .4
    heading = atan2(me.vel[1], me.vel[0] + drift)
    rot = rs.Angle(yaw=me.yaw, pitch=me.pitch, roll=me.roll).as_rot_mat()

    def lateral(axis):
        return axis.y * cos(heading) - axis.x * sin(heading)

    error = atan2(-lateral(rot.forward), lateral(rot.right))
    # At 15 Hz, two full yaw inputs and two opposite inputs give about
    # .162 rad, three each give .365. Scale the outer pulses between
    # them and compensate for damping at partial stick deflection.
    amount = min(1., max(0., (abs(error) - .162) / .203))
    trim = amount * (1. - amount)
    yaw = (amount + .064*trim, 1., 1., -1., -1., -amount + .059*trim)
    sign = 1 if error > 0 else -1
    # Coasting just before the wall keeps the car behind the rebound.
    # Alternatives adjust the first launch or the last chase, depending
    # on how many separated contacts must precede the wall.
    start, stop, trim_at, tilt = {
        "double_touch": ((4, 20, 0, 0.), (6, 14, 7, .33), (5, 17, 11, -1.)),
        "triple_touch": ((8, 25, 0, 0.), (8, 24, 18, -.2), (8, 23, 18, -.2)),
        "quad_touch": ((8, 24, 0, 0.), (8, 24, 23, .08), (8, 25, 23, -.12)),
    }[name][variant % 3]
    plan = [Controls(yaw=sign*yaw[i] if i < len(yaw) else 0., boost=start <= i < stop)
            for i in range(42)]
    if tilt:
        def adjust(now):
            # Tilt only during the powered chase. Don't turn away from
            # the approach if a longer setup hasn't reached the ball yet.
            chasing = now.me.direction * now.velocity[1] > 800
            return Controls(pitch=tilt if chasing else 0., boost=start <= trim_at < stop)
        plan[trim_at] = adjust
    return plan


def _carry_approach(frame):
    """Align to the drifting intercept line, then check the spin before contact."""
    me = frame.me
    cross = frame.ball[0] - me.pos[0] + .26 * (frame.velocity[0] - me.vel[0])
    heading = atan2(me.vel[1], me.vel[0] + cross)
    rotation = rs.Angle(yaw=me.yaw, pitch=me.pitch, roll=me.roll).as_rot_mat()

    def lateral(axis):
        return axis.y * cos(heading) - axis.x * sin(heading)

    turn = atan2(-lateral(rotation.forward), lateral(rotation.right))
    # Each full 15 Hz yaw pulse adds about .04055 rad to the travel of
    # each following tick. A symmetric n-pulse turn and brake covers n² steps.
    # Blend the two outer pulses including damping at partial deflection.
    n = min(3, int((abs(turn)/.04055)**.5))
    amount = min(1., max(0., (abs(turn)/.04055 - n*n) / (2*n+1)))
    trim = amount * (1. - amount)
    yaw = [amount + .064*trim] + [1.]*n + [-1.]*n + [-amount + .059*trim]
    sign = 1 if turn > 0 else -1
    return [Controls(yaw=sign*yaw[i] if i < len(yaw) else 0., boost=8 <= i < 25) for i in range(42)]


def _carry_pursuit(frame, *, approaching):
    """Aim below the incoming ball in the banked car's own flight plane."""
    me = frame.me
    offset = tuple(b - c for b, c in zip(frame.ball, me.pos))
    velocity = tuple(c - b for b, c in zip(frame.velocity, me.vel))
    closing = sum(p*v for p, v in zip(offset, velocity)) / max(1., hypot(*offset))
    x, y, z = (p - .20*v for p, v in zip(offset, velocity))
    rotation = rs.Angle(yaw=me.yaw, pitch=me.pitch, roll=me.roll).as_rot_mat()

    def project(axis):
        return x*axis.x + y*axis.y + z*axis.z

    def rate(axis):
        return sum(w*a for w, a in zip(me.angular, axis.as_tuple()))

    # Keep the ball on the top of the nose. After contact the collision
    # pitches the car up. Lower the aim to avoid rising past the next hit.
    ahead = max(120., project(rotation.forward))
    yaw = atan2(project(rotation.right), ahead)
    pitch = atan2(project(rotation.up), ahead) - (.18 if approaching else .46)
    return Controls(yaw=_clip(5*yaw - .9*rate(rotation.up)),
                    pitch=_clip(5*pitch + .9*rate(rotation.right)),
                    boost=closing < (445 if approaching else 290))


def demonstration(name, frame0, rng, *, variant=0):
    """Propose control inputs only. A simulated success is still required."""
    if name == "flip_reset":
        # Try a slight nose-down lead against the wheel impact impulse.
        trim = (-.06, 0., -.12)[variant % 3]
        return [lambda frame: wheel_aim(frame, trim=trim)] * 22
    if name == "backboard":
        if variant:
            return _read_board(frame0, variant)
        delay = rng.randrange(7)
        return line_up(frame0, frame0.me.direction * pi / 2, [Controls(boost=i >= delay) for i in range(26)])
    if name in _TOUCHES:
        return _chain_approach(name, frame0, variant)
    if name == "air_dribble":
        approach = _carry_approach(frame0)
        if variant == 2:
            # Adjust on the way in as well as between separated contacts.
            contacted = False

            def pursue(frame):
                nonlocal contacted
                contacted |= frame.touched
                return _carry_pursuit(frame, approaching=not contacted)

            return approach[:6] + [pursue] * 39
        return approach
    raise ValueError("No scripted proposal for this aerial drill")


def carry_follow(frame):
    """Match the ball after a verified first touch, rather than holding boost."""
    return _carry_pursuit(frame, approaching=False)


def _rebounded(before, after):
    # A clean reversal above the crossbar, near the flat end wall. Reject
    # corners, ceiling ramps, car hits and turns too far from the wall.
    d = after.me.direction
    return (d * before.velocity[1] > 250 and d * after.velocity[1] < -120
            and all(abs(f.ball[0]) < 2850 and 740 < f.ball[2] < 1760
                    and 5020 - abs(f.velocity[1]) * (after.time - before.time)
                    <= d * f.ball[1] <= 5060 for f in (before, after)))


def _on_target(frame):
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    d = frame.me.direction
    if d * vy < 500:
        return False
    t = (5120 - d * y) / (d * vy)
    return 0 < t < 2 and abs(x + t * vx) < 800 and 90 < z + t * (vz - 325 * t) < 550


class _Flight:
    def __init__(self, slot, skill):
        self.slot, self.skill = slot, skill
        self.closed = self.separated = self.rebound = self.extra_setup = False
        self.count = 0
        self.paid = 0.
        self.acquired = self.contact = self.dodge = -10.
        self.reset = False
        self.approach = None
        self.follow = self.inverted = 0.
        self.initial_up = None
        self.settled = False

    def _credit(self, value, success=False):
        # Only pay a new high-water mark, including after a near miss.
        delta = max(0., value - self.paid)
        self.paid += delta
        if success and self.skill != "flip_reset":
            self.closed = True
        return delta, success

    def step(self, sim, before, after, command, done):
        if self.closed:
            return 0., False
        car = after.me
        if (not 0 < after.time - before.time <= .068 or after.time > 6
                or before.me.id != car.id or car.demolished or car.pos[2] < 160
                or after.ball[2] < 200 or after.scores[1 - car.team] > before.scores[1 - car.team]
                or any(sim.frame(i).touched for i in range(len(sim._cars)) if i != self.slot)):
            self.closed = True
            return 0., False
        self.closed = done
        gap = dist(car.pos, after.ball)
        # A full, contact-free sample outside the combined hitboxes must
        # precede each impact. Ignore hits spanning a decision boundary.
        fresh = after.touched and self.separated and gap < 520
        if after.touched:
            self.separated = False
        elif gap > 185:
            self.separated = True
        if self.skill == "flip_reset":
            return self._flip(sim, before, after, command, gap, fresh)
        if car.grounded:
            self.closed = True
            return 0., False
        if self.approach:
            # Getting a setup touch is only the start. The next touch
            # requires powered pursuit between the separated contacts.
            if (self.count or self.skill == "backboard") and not after.touched and command.boost:
                self.follow += max(0., before.me.boost - car.boost)
            if not self.count and not self.rebound:
                credit = self.approach.correct(before, after, command)
                if not self.approach.aligned:
                    self.closed |= after.touched
                    return self._credit(credit)
                if not after.touched and not _rebounded(before, after):
                    return self._credit(credit)
            if fresh and (self.count or self.rebound) and self.follow < 3:
                self.closed = True
                return 0., False
        if self.skill == "air_dribble":
            return self._carry(after, gap, fresh)
        required = _TOUCHES.get(self.skill, 1)
        if not after.touched and _rebounded(before, after):
            self.rebound = self.count == required - 1
            if not self.rebound:
                self.closed = True
                return 0., False
        if fresh:
            if self.rebound:
                if _on_target(after) or after.scores[car.team] > before.scores[car.team]:
                    return self._credit(1.2, True)
                self.closed = True
                return self._credit(.76 if after.velocity[1] * car.direction > 300 else .58)
            # An extra independent hit before the wall belongs to a longer
            # chain. Consecutive physics samples of one collision remain one.
            self.extra_setup = self.count >= required - 1
            if self.extra_setup or after.velocity[1] * car.direction < 350:
                self.closed = True
                return 0., False
            self.count += 1
            if self.count < required - 1:
                self.follow = 0.
            return self._credit(.42 * min(1., self.count / (required - 1)))
        if self.rebound:
            # A wall bounce needs no learner input in the read drill.
            # Only reward actually approaching the returning ball there.
            progress = max(0., 1 - gap / 700)
            return self._credit((.46 if required > 1 else 0.) + .11 * progress)
        if required > 1 and self.count and self.separated and not after.touched:
            if self.count >= required - 1:
                # Reward a plausible backboard setup only after the
                # required independent hits. The rebound still has to happen.
                vx, vy, vz = after.velocity
                forward = vy * car.direction
                if forward > 500:
                    x, y, z = after.ball
                    eta = (5020 - car.direction * y) / forward
                    if 0 < eta < 1.4 and abs(x + eta*vx) < 2700 and 740 < z + eta*(vz - 325*eta) < 1760:
                        return self._credit(.46)
            elif 185 < gap < 390 and gap < dist(before.ball, before.me.pos):
                # Closing the gap after a genuine separation is distinct
                # from sitting on the ball or collecting another touch.
                return self._credit(.42 * (self.count + .4) / (required - 1))
        return 0., False

    def _carry(self, frame, gap, fresh):
        car = frame.me
        if (abs(frame.ball[0]) > 3930 or abs(frame.ball[1]) > 4950 or frame.ball[2] > 1880
                or (self.count and gap > 445)):
            self.closed = True
        elif fresh:
            if (frame.ball[2] < car.pos[2] + 35 or frame.velocity[1] * car.direction < 250
                    or dist(frame.velocity, car.vel) > 800):
                self.closed = True
                return 0., False
            if not self.count:
                self.first = frame.time, frame.ball[1]
            self.count += 1
            self.follow = 0.
            if (self.count >= 3 and frame.time - self.first[0] >= .48
                    and (frame.ball[1] - self.first[1]) * car.direction >= 300):
                return self._credit(1.2, True)
            return self._credit(.2 * min(3, self.count))
        elif (self.count and self.separated and not frame.touched and 185 < gap < 370
              and frame.ball[2] > car.pos[2] + 35 and frame.velocity[1] * car.direction > 250):
            closing = sum((p - q) * (v - w) for p, q, v, w in zip(frame.ball, car.pos, car.vel, frame.velocity))
            if 0 < closing / gap < 420 and dist(frame.velocity, car.vel) < 530:
                return self._credit(.2 * min(3, self.count) + .1 * (370 - gap) / 185)
        return 0., False

    def _flip(self, sim, before, after, command, gap, fresh):
        car = after.me
        # RocketSim can report grounded for the instant all four wheels
        # touch the ball, one decision before the body hit. Exclude every
        # arena surface and require its native airborne reset confirmation.
        x, y, z = car.pos
        if abs(x) > 3800 or abs(y) > 4800 or z > 1800 or (car.grounded and gap > 155):
            self.closed = True
            return 0., False
        if not self.reset:
            # Freeze the last free-flight sample. The wheel impulse can
            # arrest an uncontrolled roll before a body hit is reported.
            native = sim._cars[self.slot].get_state()
            if (not after.touched and not car.grounded and not after.flip_available
                    and self.contact < 0 and self.acquired < 0
                    and not any(native.wheels_with_contact)):
                old = cos(before.me.roll) * cos(before.me.pitch)
                new = cos(car.roll) * cos(car.pitch)
                if self.initial_up is None:
                    self.initial_up = old
                if command.roll or command.pitch:
                    self.inverted += max(0., old - new)
                # Wiggling around the initial angle cannot build up a turn.
                self.inverted = min(self.inverted, max(0., self.initial_up - new))
                self.settled = gap < 210 and self.inverted >= .18 and new < -.7 and hypot(*car.angular) < 3.9
            if fresh:
                self.contact = after.time
            if before.flip_available is False and after.flip_available is True and gap < 205:
                self.acquired = after.time
            if (after.flip_available and not car.grounded and self.settled
                    and after.time - min(self.acquired, self.contact) < .14
                    and native.got_flip_reset() and controlled_exit(car, command)):
                self.reset = True
                return self._credit(.86, True)
            if fresh:
                return self._credit(.14 if self.inverted >= .18 else 0.)
            if 185 < gap < 430 and cos(car.roll) * cos(car.pitch) < -.6:
                return self._credit(.09 * min(1., self.inverted / .35))
        else:
            if (command.jump and before.flip_available and after.flip_available is False
                    and sim._cars[self.slot].get_state().has_flipped):
                self.dodge = after.time
            if fresh and after.time - self.dodge < .55 and _on_target(after):
                self.closed = True
                return self._credit(1.2)
        return 0., False
