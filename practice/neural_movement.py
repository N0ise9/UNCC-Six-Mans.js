"""Flight attitude and dodge mechanics with RocketSim-verified landings."""
from math import atan2, cos, dist, hypot, pi, remainder, sin, tau

import RocketSim as rs

from arena import Controls


SKILLS = ("air_control", "wave_dash", "speed_flip", "half_flip")
DEMOS = SKILLS


def reset(sim, size, slot, skill, rng, level, *, wave_ground=None):
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != size * 2
            or type(slot) is not int or not 0 <= slot < size * 2
            or skill not in SKILLS or not 0 <= level <= 1):
        raise ValueError("Invalid movement drill")
    sim._begin(False)
    d = 1 if slot % 2 == 0 else -1
    u = rng.uniform
    x, y = u(-650, 650), d * u(-3750, -3350)
    pitch = roll = vx = vz = 0.
    yaw = d * pi / 2 + u(-1, 1) * (.025 + .3 * level)
    z, speed, boost = 17, u(1190, 1280) - 530 * level, u(75, 100) - 32 * level
    ball = rs.BallState(pos=rs.Vec(x, d * u(900, 1650), rs.RLConst.BALL_REST_Z))
    if skill == "air_control":
        y, z = d * u(-1800, -900), u(610, 825)
        vx, vz, speed = u(-65, 65), u(255, 370), u(805, 880)
        roll = rng.choice((-1, 1)) * (u(.88, 1.1) + level * 1.98)
        pitch = .18 + u(-.45, .45) * level
        ball = rs.BallState(pos=rs.Vec(x + u(-1, 1) * (15 + 375 * level),
                                      y + d * (u(690, 760) + 270 * level), z + 140 + 185 * level),
                            vel=rs.Vec(vx + level * u(-260, 260), d * u(270, 335), vz - 72))
    elif skill == "wave_dash":
        if wave_ground is None:
            wave_ground = rng.random() < .5
        if not wave_ground:
            # Recover from a nose-down descent. A correctly timed dodge alone
            # cannot substitute for bringing the rear wheels down first.
            z, vz = u(122, 150) + 165 * level, u(-246, -234) + 140 * level
            pitch, roll = u(-.12, -.04) + u(-.4, .06) * level, u(-.65, .65) * level
        boost = 0.
    elif skill == "half_flip":
        yaw -= d * pi
        speed = u(645, 805) - 360 * level
    sim._arena.ball.set_state(ball)
    airborne = z > 20
    sim._cars[slot].set_state(rs.CarState(
        pos=rs.Vec(x, y, z), vel=rs.Vec(vx, d * speed, vz), boost=boost,
        rot_mat=rs.Angle(yaw=yaw, pitch=pitch, roll=roll).as_rot_mat(),
        is_on_ground=not airborne, wheels_with_contact=(not airborne,) * 4,
        has_jumped=airborne, has_double_jumped=skill == "air_control",
        air_time_since_jump=.3 if airborne else 0.))
    # Leave the run-up clear. Other cars still participate in the play.
    lanes = iter((-1, 1)), iter((0, -1, 1))
    for i, car in enumerate(sim._cars):
        if i != slot:
            rival = (slot - i) % 2
            cx = next(lanes[rival]) * 2250 + u(-200, 200)
            cy = d * (u(3350, 4070) if rival else u(-3900, -3000))
            heading = atan2(ball.pos.y - cy, ball.pos.x - cx)
            car.set_state(rs.CarState(pos=rs.Vec(cx, cy, 17), rot_mat=rs.Angle(yaw=heading).as_rot_mat(),
                                      boost=u(25, 85)))
    sim._observe()
    return _Move(skill, slot, speed, ground_wave=skill == "wave_dash" and not airborne)


def _axis(error, tolerance):
    return int(error > tolerance) - int(error < -tolerance)


def _air_control(frame, delay):
    """Roll upright while tracking the moving ball in the car's local axes."""
    car = frame.me
    dx, dy, dz = (b - p for b, p in zip(frame.ball, car.pos))
    vx, vy, vz = (v - u for v, u in zip(frame.velocity, car.vel))
    gap = hypot(dx, dy, dz)
    closing = -(vx*dx + vy*dy + vz*dz) / max(1., gap)
    # Both bodies fall together. Approximate the remaining powered approach
    # with constant acceleration and shorten the lead as contact approaches.
    eta = ((closing**2 + 2000 * max(0., gap - 140))**.5 - closing) / 1000
    x, y, z = dx + vx*.75*eta, dy + vy*.75*eta, dz + vz*.75*eta
    c, s = cos(car.yaw), sin(car.yaw)
    a, b = cos(car.roll), sin(car.roll)
    wx, wy, wz = car.angular
    roll_rate = -(wx*c + wy*s)*cos(car.pitch) - wz*sin(car.pitch)
    pitch_rate = wx*s - wy*c
    yaw_rate = wz*cos(car.pitch) - (wx*c + wy*s)*sin(car.pitch)
    yaw = remainder(atan2(y, x) - car.yaw, tau)*cos(car.pitch) - .11*yaw_rate
    pitch = atan2(z, hypot(x, y)) - car.pitch - .11*pitch_rate
    roll = remainder(-car.roll - .1*roll_rate, tau)
    # Accelerate after establishing the line. A fixed roll pulse loses
    # control on steeper banks and can boost away from a crossing ball.
    return Controls(boost=frame.time >= delay, pitch=_axis(a*pitch + b*yaw, .025),
                    yaw=_axis(a*yaw - b*pitch, .025), roll=_axis(roll, .04))


def _wave_dash(frame, height):
    """Keep the rear wheels low, then drive through the landing."""
    m = frame.me
    if m.grounded or not frame.flip_available:
        return Controls(throttle=1.)
    if m.pos[2] < height and m.vel[2] < -40:
        return Controls(throttle=1., jump=True, pitch=-1.)

    # A tilted takeoff can introduce lateral momentum. Aim slightly into
    # that drift while leveling the roll and holding a nose-up attitude.
    d = m.direction
    drift = atan2(-d*m.vel[0], d*m.vel[1])
    yaw = remainder(d*pi/2 - m.yaw, tau) - .3*drift
    c, s = cos(m.yaw), sin(m.yaw)
    wx, wy, wz = m.angular
    pitch_rate = wx*s - wy*c
    roll_rate = -(wx*c + wy*s)*cos(m.pitch) - wz*sin(m.pitch)

    def clip(value):
        return max(-1., min(1., value))

    return Controls(throttle=1., pitch=clip(4*(.34 - m.pitch) - .75*pitch_rate),
                    yaw=clip(3.5*yaw - wz), roll=clip(-3.5*(m.roll + .15*roll_rate)))


def demonstration(name, frame0, rng, *, variant=0):
    """Proposals for the simulator. Retain only verified sequences."""
    car = frame0.me
    if name == "air_control":
        delay = (.33, .2, .47)[variant % 3]
        return [lambda frame: _air_control(frame, delay)] * 25
    if name == "wave_dash":
        # Tap jump for one control tick. From there use the same observed
        # descent as airborne entries, not a timer for the second press.
        launch = [Controls(throttle=1., jump=True, pitch=1.)] if car.grounded else []
        height = (57, 54, 51)[variant % 3]
        return launch + [lambda frame: _wave_dash(frame, height)] * 20
    if name not in ("half_flip", "speed_flip"):
        raise ValueError("Unknown movement demonstration")
    reverse = name == "half_flip"
    # Correct the starting heading before takeoff. Give slower starts a
    # run-up so the diagonal flip can actually reach supersonic speed.
    heading = car.direction * (-pi/2 if reverse else pi/2)
    error = remainder(car.yaw - heading, tau)
    side = 1 if error > 0 else -1
    # The other diagonal can clear a deflection across the landing lane.
    if variant % 3 == 1 and (not reverse or abs(error) < .10):
        side = -side
    if not reverse:
        # Settle the turn before jumping. Reserve enough of even the lowest
        # boost supply for the diagonal dodge and the entire pitch cancel.
        pace = (1570, 1530, 1610)[variant % 3]
        ticks = min(6, max(4, round((pace - abs(car.vel[1])) / 100)))

        def straighten(frame):
            me = frame.me
            steer = (remainder(heading - me.yaw, tau) - .052*me.angular[2]) / .176
            return Controls(throttle=1., boost=True, steer=max(-1., min(1., steer)))

        run = [straighten]*(ticks - 1) + [Controls(throttle=1., boost=True)]
        # Cut boost after canceling. Steer into the first tire contact,
        # then unwind the turn so momentum stays upfield through the exit.
        landing = {18: .75*side, 19: side, 20: -.29*side}
        return run + [Controls(throttle=1., jump=i in (0, 2), boost=i <= 12,
                               steer=landing.get(i, 0.), yaw=side if i == 2 else 0.,
                               pitch=-1. if i == 2 else int(3 <= i <= 11))
                      for i in range(26)]
    # Reverse under feedback before jumping. Turning at full lock for a
    # fixed tick misses the takeoff line on both shallow and steep starts.
    # Compensate for the roll's tire impulse at this entry speed.
    lead = (.000115*(car.direction*car.vel[1] - 500) - .043)*side

    def align(frame):
        me = frame.me
        angle = remainder(me.yaw - heading, tau)
        steer = (angle + .055*me.angular[2] + lead)/.136
        return Controls(-1., steer=max(-1., min(1., steer)))

    # Releasing the cancel at tick 10 leaves the car rolling on landing.
    run = [align]*3 + [Controls(-1.)]
    return run + [Controls(throttle=-1 if i < 6 else 1, jump=i in (0, 2),
                           # Unwind the landing turn so the car stays on line after release.
                           steer=-side*(1. if i == 18 else .65) if i in (18, 19) else 0.,
                           pitch=1 if i == 2 else -int(7 <= i <= 11),
                           roll=side if 6 <= i <= 16 else 0,
                           yaw=side if 9 <= i < 16 else 0)
                  for i in range(25)]


class _Move:
    def __init__(self, skill, slot, speed, *, ground_wave=False):
        self.skill, self.slot, self.speed = skill, slot, speed
        self.jump = self.flip = None
        self.ground_wave = ground_wave
        self.released = False
        self.closed = self.cancel = self.fast = False
        self.pitched_up = self.corrected_roll = False
        self.boosted = self.stable = 0
        # Watch the drive out for another third of a second. A car can
        # cross the right heading for one instant while still spinning.
        self.landing_steps = 7 if skill in ("half_flip", "speed_flip") else 2
        self.paid = 0.

    def _credit(self, target, success=False):
        delta = max(0., target - self.paid)
        self.paid += delta
        self.closed |= success
        return delta, success

    def _miss(self):
        self.closed = True
        return 0., False

    def step(self, sim, before, after, command, done):
        m = after.me
        if (self.closed or m.demolished or before.me.id != m.id
                or not 0 < after.time - before.time <= .068 or after.time > 2.5):
            return self._miss()
        self.closed = done
        state = sim._cars[self.slot].get_state()
        if state.car_contact_cooldown_timer > 0:
            return self._miss()
        if self.skill == "air_control":
            if command.roll and abs(m.roll) < abs(before.me.roll) - .03:
                self.corrected_roll = True
            return self._air(sim, state, after, command)
        if after.touched:
            return self._miss()
        speed = m.direction * m.vel[1]
        torque = state.flip_rel_torque
        if self.skill == "wave_dash":
            if self.flip is None:
                old = before.me
                if self.ground_wave and self.jump is None:
                    if after.time > .55 or not old.grounded:
                        return self._miss()
                    if command.jump and state.has_jumped and not m.grounded and m.vel[2] > 0:
                        self.jump = after.time
                        return self._credit(.04)
                    return (0., False) if m.grounded else self._miss()
                if self.ground_wave and not command.jump and not old.grounded and not m.grounded:
                    self.released = True
                if command.pitch > .5 and m.pitch > old.pitch + .02 and not m.grounded:
                    self.pitched_up = True
                if (self.pitched_up and (not self.ground_wave or self.released)
                        and command.jump and before.flip_available and not old.grounded
                        and old.pos[2] < 57 and old.vel[2] < -40 and old.pitch > .08
                        and command.pitch < -.5 and torque.y > .7
                        and speed > old.direction * old.vel[1] + 290):
                    self.flip = after.time
                elif m.grounded or state.has_flipped or not after.flip_available:
                    return self._miss()
                else:
                    ready = self.pitched_up and .08 < m.pitch < .52 and abs(m.roll) < .35
                    return self._credit(.12 if ready else .08 if self.released else 0.)
            if after.time - self.flip > .2 or speed < self.speed + 235:
                return self._miss()
            return self._land(m, speed, .35)

        reverse = self.skill == "half_flip"
        if self.jump is None:
            if after.time > .55:
                return self._miss()
            if command.jump and before.me.grounded and state.has_jumped and not m.grounded:
                forward = cos(before.me.yaw) * before.me.vel[0] + sin(before.me.yaw) * before.me.vel[1]
                if reverse and forward > -250:
                    return self._miss()
                self.jump = after.time
                return self._credit(.06)
            return 0., False
        if self.flip is None:
            if after.time - self.jump > .35 or m.grounded:
                return self._miss()
            if not state.has_flipped:
                return 0., False
            # Native dodge torque separates a diagonal dodge from a jump
            # with yaw, or a backflip from just turning around in the air.
            if (not command.jump or not before.flip_available
                    or (torque.y > -.6 if reverse else torque.y < .4 or abs(torque.x) < .25)):
                return self._miss()
            self.flip = after.time
            return self._credit(.24)
        elapsed = after.time - self.flip
        if elapsed > 1.45 and not self.stable:
            return self._miss()
        if not self.cancel:
            if elapsed > (.41 if reverse else .14):
                return self._miss()
            if (command.pitch < -.5 if reverse else command.pitch > .5) and state.has_flipped:
                self.cancel = True
        if not reverse:
            if command.boost and m.boost > 0 and not m.grounded and abs(m.pitch) < .7:
                self.boosted += 1
            if elapsed < .75 and state.is_supersonic and speed > 2050 and self.boosted >= 3:
                self.fast = True
        if elapsed < .5:
            return self._credit(.44 if self.cancel else 0.)
        if not self.cancel or (not reverse and not self.fast):
            return 0., False
        minimum = self.speed + 90 if reverse else 1800
        if speed < minimum:
            return self._miss()
        return self._land(m, speed, .58)

    def _land(self, car, speed, partial):
        if not car.grounded:
            if self.stable:
                return self._miss()
            return self._credit(partial)
        if (car.pos[2] > 35 or abs(car.pitch) > .22 or abs(car.roll) > .25
                or car.direction * sin(car.yaw) < .87 or abs(car.vel[0]) > speed * .55):
            return self._miss()
        self.stable += 1
        return self._credit(1.2, True) if self.stable == self.landing_steps else self._credit(partial + .18)

    def _air(self, sim, state, frame, command):
        m = frame.me
        if (m.grounded or m.pos[2] < 220 or frame.ball[2] < 270
                or any(sim.frame(i).touched for i in range(len(sim._cars)) if i != self.slot)):
            return self._miss()
        if frame.touched:
            if self.stable >= 3 and self.boosted >= 2 and m.direction * frame.velocity[1] > 550:
                return self._credit(1.2, True)
            return self._miss()
        gap = dist(frame.ball, m.pos)
        aim = sum((a - b) * v for a, b, v in zip(frame.ball, m.pos, state.rot_mat.forward.as_tuple()))
        if self.corrected_roll and abs(m.roll) < .45 and hypot(*m.angular) < 2.75 and aim > .93 * gap:
            self.stable += 1
            if command.boost and m.boost > 0:
                self.boosted += 1
            return self._credit(.07 * min(self.stable, 3) + (.2 if self.boosted >= 2 and gap < 380 else 0.))
        self.stable = self.boosted = 0
        return 0., False
