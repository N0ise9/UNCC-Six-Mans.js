"""RocketSim jump control, catches and finishes from the floor, walls and ceiling."""
from functools import lru_cache
from math import atan2, cos, dist, hypot, pi, remainder, sin, sqrt, tau

import RocketSim as rs

import academy_finishing
from arena import Controls
from neural_air import Approach
from neural_trials import _car


SKILLS = ("diagonal_flip", "dodge", "double_jump", "air_roll_shot", "power_shot",
          "reverse_aerial", "flip_shot", "wall_shot", "catch", "doomsee", "hook_shot",
          "fast_aerial", "ceiling_shot")
DEMOS = SKILLS


def _shot_heading(x, y, vx, vy, cx, cy):
    # Aim at the moving ball's approach line before leaving the ground.
    return atan2(y + .6 * vy - cy, x + .6 * vx - cx)


def reset(sim, size, slot, skill, rng, level, *, academy=False):
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != size * 2
            or type(slot) is not int or not 0 <= slot < size * 2
            or skill not in SKILLS or not 0 <= level <= 1):
        raise ValueError("Invalid attack drill")
    sim._begin(False)
    d = 1 if slot % 2 == 0 else -1
    u, side = rng.uniform, rng.choice((-1, 1))
    # Use attacking coordinates for Y. Side is an independent world-X mirror.
    x, y, z = u(-110, 110) + u(-600, 600) * level, u(2580, 2950), rs.RLConst.BALL_REST_Z
    vx, vy, vz = u(-210, 210) * level, 0., 0.
    cx, cy, cz = x + u(-220, 220) * level, y - (835 + 550 * level), 17
    dx, dy, dz = 0., u(920, 1040), 0.
    yaw, roll = d * pi / 2, 0.
    flying = False
    if skill in ("diagonal_flip", "dodge"):
        # The ball marks which side to dodge toward, beyond the landing zone.
        cx, cy = x, -3400
        x, y = x + side * (1050 + 350 * level), -900
        dy = u(790, 940) + 380 * level
        yaw += u(-.16, .16) * level
    elif skill == "double_jump":
        cy, z, vz = y - 730 - 175 * level, 325 + 65 * level, 250
    elif skill == "fast_aerial":
        cy, dy, z, vz = y - 1180 - 400 * level, 770, 780 + 290 * level, 275
        if academy:
            # Center the randomized takeoff lane on the developing pass.
            # The two jumps give little sideways authority before the
            # ball starts dropping.
            cx = x + 1.09*vx + .66*(cx-x)
    elif skill in ("air_roll_shot", "reverse_aerial"):
        flying = True
        z, cz = 665 + 310 * level, 650 + 235 * level
        cy, dy, vz, dz = y - 745 - 345 * level, 1120, 90, 110
        if skill == "reverse_aerial":
            # Roll into inverted flight and stabilize before the hit.
            cy, roll = y - 1250 - 345 * level, side * u(.35, .55 + .45 * level)
        else:
            # Vary the nose error independently of the striking corner.
            # A memorized roll and boost cannot line up the approach.
            cx += side * u(43, 50)
            yaw += rng.choice((-1, 1)) * u(.14, .18 + .15 * level)
            if academy:
                cy -= 620  # Leave room to line up, bank and check the spin.
        if academy:
            # An airborne car cannot steer with its wheels. Carry part
            # of the crossing speed into the approach. Leave a random
            # residual offset for the pilot to correct under power.
            t = (sqrt(dy**2 + 2000*(y-cy-155)) - dy)/1000
            dx = (.85 if skill == "air_roll_shot" else .75)*((x-cx)/t + vx)
    elif skill == "power_shot":
        y += 650
        # Approach across a rising pass. Launching straight up the pitch
        # cannot turn initial speed into a shot without lining up first.
        # Center the approach spread on the incoming pass at the expected
        # time of impact. With an independent offset, a wide crossing ball
        # could require a lateral sprint and a power strike at once.
        crossing = x + .50*vx
        cx = crossing + .14*level*crossing + side * (u(145, 172) + 35 * level)
        dy, cy = 1270, y - 985 - 455 * level
        z, vz = 160, u(180, 195) + 65 * level
        vy = -280 - 390 * level
    elif skill == "flip_shot":
        cy, dy, vy = y - 740 - 290 * level, 990, 95
        yaw = _shot_heading(x, d*y, vx, d*vy, cx, d*cy) + side * u(.26, .31 + .15 * level)
    elif skill == "wall_shot":
        # All four wheels on the side wall, nose pointing downfield.
        cx, cz, roll = side * 4079, 610 + 410 * level, d * side * pi / 2
        # The ball is off the wall, beyond a passive drive along it.
        x, y, z = side * (3890 - 85 * level), u(480, 560), cz + 15
        cy, dy, vy, vz = y - 740 - 370 * level, 1600, 130, 75
        if academy:
            # Center the pass on a reachable jump off the wall. Leave
            # lateral motion in the intercept to vary launch and pitch.
            closing = dy-vy
            t = (sqrt(closing**2 + 2000*(y-cy-135)) - closing)/1000
            x -= .82*t*vx
    elif skill == "catch":
        # Leave room to finish the carry before the goal line. Even an
        # introductory drop crosses the car's path and requires steering.
        y -= 2600
        vx = (32 + .85 * abs(vx)) * (1 if vx > 0 else -1 if vx < 0 else side)
        vy = u(430, 740)
        closing = u(140, 280)
        dy = vy + closing
        z, vz = u(285, 325) + 100 * level, u(-190, -130) - 25 * level
        fall = (vz + (vz * vz + 1300 * (z - 150)) ** .5) / 650
        # Fast approaches have less acceleration in reserve. Keep the
        # landing point reachable inside the 450 uu/s arrival limit.
        cy = y - closing * fall - u(55, 85) - 37 * level
        cx = x + u(-80, 80) * level
    elif skill == "doomsee":
        # Drive across the opponent's back wall toward the near post.
        cx, cy, cz = side * (1290 + 390 * level), 5103, 570 + 275 * level
        yaw, roll = (pi if side > 0 else 0), d * side * pi / 2
        dx, dy = -side * 1180, 0.
        x, y, z = side * 495, 4960 - 110 * level, 470 + 165 * level
        vx, vz = -side * (250 + 150 * level), 105
        if academy:
            # The faster pass needs a wider origin. Otherwise it has
            # already crossed center and is dropping out of the strike
            # window by the time the car gets across the post.
            x += side * (205 * level + u(-18, 18))
            vx += side * u(-10, 10)
            y += u(-9, 9)
            height = u(-55, 55)
            cz, z = cz + height, z + height + u(-8, 8)
    elif skill == "hook_shot":
        # Approach from the outside of a rolling ball and cut across its path.
        cx, cy = x + side * (345 + 200 * level), y - 890 - 310 * level
        yaw += side * d * (.98 + .22 * level)
        dy, dx = sin(yaw) * d * 1130, cos(yaw) * 1130
        vy = 360
    elif skill == "ceiling_shot":
        cx, cy, cz, roll = x, y - 1840 - 415 * level, 2031, pi
        dy, z, vz = 1130, 1500 + 170 * level, 385
        if academy:
            # The car falls without jumping. Start over the crossing
            # lane, with a lateral error to correct during the drop.
            cx += vx*(1.45+.35*level) + u(-1., 1.)*(9.+23.*level)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, d * y, z), vel=rs.Vec(vx, d * vy, vz)))
    sim._cars[slot].set_state(rs.CarState(
        pos=rs.Vec(cx, d * cy, cz), vel=rs.Vec(dx, d * dy, dz),
        rot_mat=rs.Angle(yaw=yaw, roll=roll).as_rot_mat(),
        boost=u(85, 100) - 35 * level, is_on_ground=not flying, wheels_with_contact=(not flying,) * 4,
        has_jumped=flying, has_double_jumped=flying))
    allies, rivals = iter((-1, 1)), iter((-1, 1, -.65 * side))
    for i, car in enumerate(sim._cars):
        if i == slot:
            continue
        ally = i % 2 == slot % 2
        lane = next(allies if ally else rivals)
        px, py = lane * 2660 + u(-140, 140), d * (-3910 if ally else 2010 + 980 * level)
        if skill == "hook_shot" and not ally and abs(lane) < 1:
            # The third challenger used to start beside the moving ball
            # and arrive before the attacking car could complete its arc.
            # Approach from goal side, still contesting a slow run-up.
            py = d * (4230 + 170 * level)
        if academy and skill == "wall_shot" and not ally and side*lane > 0:
            # The same-wing challenger should pressure the wall approach.
            # Starting that car downfield on the first bounce line blocked
            # even correctly placed strikes. Keep the far-side defenders.
            py = d * (-500 + 1100*level)
        if skill == "catch":
            # Chasing from separate lanes leaves time to collect a tall
            # rebound before another car can disrupt a correct catch.
            px, py = (lane*3150, -d*3000) if ally else (lane*2350, d*(-4050 + 225*level))
        car.set_state(_car(px, py, 17, atan2(d * y - py, x - px), 330, u(30, 80)))
    sim._observe()
    return _Attack(slot, skill, sim.frame(slot), side, level)


def _power_shot(frame, variant):
    """Lead the rising pass and strike through it toward the goal center."""
    car = frame.me
    x, y, _ = frame.ball
    vx, vy = frame.velocity[:2]
    side = 1 if car.pos[0] > x + .50*vx else -1
    d = car.direction
    # The ball crosses the approach in roughly half a second. Offset
    # the car by the shot angle as well as the incoming lateral motion.
    slope = side * (x + .52*vx) / max(1., 5120 - d*(y + .52*vy))
    offset = (side*(car.pos[0] - x - .555*vx) - 112.5*slope - 200.) / 100.
    run = (d*(y - car.pos[1]) - 1200.) / 200.
    # Fit the wheel angle to independent RocketSim practice strikes.
    # A wider cut needs more time on the wheels. The two longer holds
    # raise the nose before a forward dodge to drive a faster shot.
    option = variant % 3
    takeoff, hold, turn, base, reach, curve, gain, taper = (
        (3, 2, 3, .927, .127, .016, .418, .032),
        (3, 3, 4, .815, .150, .041, .369, .064),
        (4, 3, 5, .702, .116, .008, .328, .062),
    )[option]
    wheel = base - reach*run + curve*run*run + (gain - taper*run)*offset
    steer = side*d*max(.01, min(1., wheel))
    dodge = takeoff + 4 if option else -1
    return [Controls(1., steer=steer if i < turn else 0., boost=i < 10,
                     jump=takeoff <= i < takeoff + hold or i == dodge,
                     pitch=-1. if i == dodge else .5 if takeoff <= i < dodge else 0.)
            for i in range(36)]


@lru_cache(maxsize=1)
def _jump_arena():
    """Private instructor forecast. Never advance the arena being graded."""
    from simulation import _init_field
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def _double_jump(frame, variant):
    """Aim the run-up to direct a moving ball toward goal without using boost."""
    m, d = frame.me, frame.me.direction
    dx, dy = frame.ball[0] - m.pos[0], d * (frame.ball[1] - m.pos[1])
    eta = max(0., dy - 150.) / max(1., d * m.vel[1] + 40.)
    drift = frame.velocity[0] * eta
    # Give the longer approaches an extra steering decision. Release jump
    # for one decision and stay neutral through the second press.
    run = (4 if dy > 820 else 3) + (0, 1, -1)[variant % 3]
    arena = _jump_arena()

    def forecast(steer):
        path = [Controls(throttle=float(i >= 2), steer=steer if i < run else 0.,
                         jump=run <= i < run + 3 or i == run + 4) for i in range(17)]
        # Fresh wheels prevent a prior forecast's suspension impulses from
        # influencing this one. The real attempt still has every other car.
        car = arena.add_car(m.team)
        try:
            car.set_state(rs.CarState(pos=rs.Vec(*m.pos), vel=rs.Vec(*m.vel),
                                      rot_mat=rs.Angle(yaw=m.yaw).as_rot_mat(), boost=m.boost,
                                      is_on_ground=True, wheels_with_contact=(True,) * 4))
            arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity)))
            for cmd in path:
                car.set_controls(rs.CarControls(throttle=cmd.throttle, steer=cmd.steer, jump=cmd.jump))
                arena.step(8)
                ball, pos = arena.ball.get_state(), car.get_state().pos
                if abs(ball.vel.y) > 1:  # This drill's incoming ball travels across the field.
                    goal = atan2(5120*d - ball.pos.y, -ball.pos.x)
                    error = remainder(atan2(ball.vel.y, ball.vel.x) - goal, tau)
                    return error, pos.z > 225 and d * ball.vel.y > 450, path
                if d * (ball.pos.y - pos.y) < 0:
                    break
            return (1.5 if d * (pos.x - ball.pos.x) > 0 else -1.5), False, path
        finally:
            arena.remove_car(car)

    # A center-line hit can still miss the goal. Refine the strike side
    # from the predicted deflection and bracket the steering corrections.
    aim = dx + drift + .05 * (frame.ball[0] + drift)
    steer = max(-1., min(1., -d * aim / max(1., dy * .14 * run)))
    lo, hi, best = -1., 1., float("inf")
    for _ in range(8):
        error, hit, path = forecast(steer)
        loss = abs(error) + (0. if hit else 5.)
        if loss < best:
            best, result = loss, path
        if loss < .015:
            break
        if error < 0:
            hi = steer
        else:
            lo = steer
        target = steer + .4 * max(-1., min(1., error))
        if not lo < target < hi:
            target = (lo + hi) / 2
        if abs(target - steer) < 1e-5:
            break
        steer = target
    return result


def _dish_preview(frame, path, limit):
    d = frame.me.direction
    field, car = academy_finishing._reset(frame)
    before = field.blue_score if d > 0 else field.orange_score
    for cmd in path:
        car.set_controls(academy_finishing._inputs(cmd))
        field.step(8)
        c = car.get_state()
        if c.ball_hit_info.is_valid:
            break
    if not c.ball_hit_info.is_valid or not c.has_flipped or abs(c.pos.x) >= 1130:
        return None
    ball = field.ball.get_state()
    error = abs(academy_finishing._error(ball, d))
    if ball.vel.y*d < 220 or error >= limit:
        return None
    # Require a clean score in the preview, just as the actual arena
    # will require on the subsequent attempt.
    car.set_controls(rs.CarControls(throttle=1.))
    field.step(130)
    if ((field.blue_score if d > 0 else field.orange_score) > before and
            car.get_state().ball_hit_info.tick_count_when_hit == c.ball_hit_info.tick_count_when_hit):
        return error
    return None


def _dish_aim(frame, path, jump, dodge, limit):
    # A fast pass can have a clean window narrower than the 1/40 pitch
    # grid. Refine scoring lines within about ten degrees separately:
    # the closest coarse shot may be at the edge of the striking corner.
    error = _dish_preview(frame, path, max(limit, .17))
    if error is None:
        return None, path
    if .034 <= error < .17:
        pitch = path[jump+1].pitch
        for offset in (2, -2, 1, -1, 3, -3):
            candidate = path.copy()
            trim = Controls(1., pitch=pitch+offset/160)
            candidate[jump+1:dodge-1] = [trim] * (dodge-jump-2)
            refined = _dish_preview(frame, candidate, min(limit, error))
            if refined is not None:
                error, path = refined, candidate
                if error < .034:
                    break
    return error, path


def dish(frame, variant):
    """Predict the crossing, then aim the jump off the back wall and the dodge independently."""
    m, d = frame.me, frame.me.direction
    side = 1 if m.pos[0] > 0 else -1
    closing = side*(frame.velocity[0]-m.vel[0])
    arrival = round(15*(side*(m.pos[0]-frame.ball[0])-100)/max(100., closing+75))
    arrival = min(19, max(6, arrival))
    best, limit = None, pi
    # A pitch adjustment during the flight changes where the car points
    # off the wall. Dodge yaw moves the striking corner vertically.
    for shift in (0, -1, 1, -2, 2):
        dodge = arrival + shift
        for jump in (variant % 2, 1-variant % 2):
            for k in (0, -2, -4, -6, 2, 4, -1, -3, -5, -7, 1, 3):
                for corner in (0., .8, -.8):
                    path = [Controls(1., jump=i in (jump, dodge),
                                     pitch=-1. if i == dodge else k/40 if jump < i < dodge-1 else 0.,
                                     yaw=side*d*corner if i == dodge else 0.)
                            for i in range(dodge+6)]
                    error, path = _dish_aim(frame, path, jump, dodge, limit)
                    if error is not None and error < limit:
                        best, limit = path + [Controls(1.)]*17, error
                        if error < .034:
                            return best
    return best or path


def demonstration(name, frame0, rng, *, variant=0):
    """Try discrete timing variations. Only the simulated sequence can earn credit."""
    if name not in SKILLS:
        raise ValueError("Unknown attack demonstration")
    if name == "double_jump":
        return _double_jump(frame0, variant)
    m = frame0.me
    direction = m.direction * (1 if frame0.ball[0] > m.pos[0] else -1)
    drift = rng.choice((0, 0, 0, -1, 1))
    if name in ("diagonal_flip", "dodge"):
        flip = 2 + max(0, drift)
        path = [Controls(1., jump=i in (0, flip), yaw=-direction if i == flip else 0,
                         pitch=-1 if name == "diagonal_flip" and i == flip else 0) for i in range(29)]
        if name == "diagonal_flip":
            return path
        # Counter the small yaw imparted by sideways wheel contact on
        # landing. Settle the steering before leaving the ground.
        heading = m.direction*pi/2 - direction * .043

        def square_up(frame):
            car = frame.me
            angle = remainder(heading - car.yaw, tau) - .055 * car.angular[2]
            return Controls(throttle=1., steer=max(-1., min(1., angle / .17)))

        return [square_up] * 3 + [Controls(1.)] + path
    if name == "fast_aerial":
        second = 4 + max(0, drift)
        return [Controls(1., boost=True, jump=i < 3 or i == second,
                         pitch=int(i < second)) for i in range(23)]
    if name == "catch":
        # Use the car's axes throughout the crossing, including the
        # rebound. World-Y speed alone misses a diagonal approach.
        aim, gain = ((20., 320.), (17., 300.), (23., 340.))[variant % 3]

        def settle(frame):
            car = frame.me
            x, y, z = frame.ball
            vx, vy, vz = frame.velocity
            dx, dy = x - car.pos[0], y - car.pos[1]
            fx, fy = cos(car.yaw), sin(car.yaw)
            eta = max(.168, (vz + (vz*vz + 1300*max(0., z - 147))**.5) / 650)
            speed = car.vel[0]*fx + car.vel[1]*fy
            slip = vx*fx + vy*fy - speed
            ahead = dx*fx + dy*fy + eta*slip
            throttle = (ahead - aim) / (gain * max(.049, eta*eta))
            # Ease off before the next decision could exceed the arrival limit.
            throttle = min(throttle, (427. + slip)*.016)
            crossing = vx*fy - vy*fx + (dx*fy - dy*fx)/eta
            steer = (-atan2(crossing, speed) - .045*car.angular[2]) / .16
            return Controls(throttle=max(0., min(1., throttle)), steer=max(-1., min(1., steer)))

        return [settle] * 90
    if name in ("power_shot", "hook_shot", "flip_shot"):
        return academy_finishing.aim(frame0, name, variant, _power_shot)
    if name == "air_roll_shot":
        # Bank the striking corner toward the ball, then brake the spin.
        hold = 3 + int(drift > 0)
        aim = 1 if m.yaw < m.direction * pi / 2 else -1
        return [Controls(roll=-direction if i < hold else direction if i == hold else 0,
                         yaw=aim if i < 2 else -aim if i < 4 else 0, boost=True)
                for i in range(41)]
    if name == "reverse_aerial":
        roll = 1 if m.roll > 0 else -1
        return [Controls(roll=roll if i < 6 + drift else 0, boost=True) for i in range(41)]
    if name == "wall_shot":
        # The local roof faces infield on either wall. Pitch off the wall
        # toward goal as the car launches, then hold the new heading.
        jump = 2 + drift
        return [Controls(1., boost=True, jump=i == jump, pitch=int(jump <= i <= jump + 1))
                for i in range(65)]
    if name == "doomsee":
        return [Controls(1., jump=i in (1, 8 + drift), pitch=-1 if i == 8 + drift else 0)
                for i in range(24)]
    return [Controls(jump=i == 19 + drift, pitch=-1 if i in (14, 19 + drift) else 0)
            for i in range(60)]


class _Attack:
    def __init__(self, slot, skill, start, side, level):
        self.slot, self.skill, self.start, self.side, self.level = slot, skill, start, side, level
        self.paid = self.roll = self.inverted = self.boosted = 0.
        self.closed = self.wall = self.detached = False
        self.turned_in = False
        if skill == "flip_shot":
            self.approach = Approach(_shot_heading(*start.ball[:2], *start.velocity[:2], *start.me.pos[:2]))
        self.approaching = False
        self.matched = self.corrections = 0
        self.returned = self.supported = self.driving = False
        self.jump = self.double = self.flip = self.strike_at = self.caught_at = None
        self.diagonal = self.lateral = self.forward = False
        self.landed = 0

    def _credit(self, stage, success=False):
        delta = max(0., (1.2 if success else stage) - self.paid)
        self.paid += delta
        self.closed |= success
        return delta, success

    def _miss(self):
        self.closed = True
        return 0., False

    def step(self, sim, before, after, command, done):
        if self.closed:
            return 0., False
        m, old, skill = after.me, before.me, self.skill
        dt = after.time - before.time
        if (not 0 < dt <= .068 or after.time > 6 or old.id != m.id or m.id != self.start.me.id
                or m.demolished or after.scores[1 - m.team]
                or any(sim.frame(i).touched for i in range(len(sim._cars)) if i != self.slot)):
            return self._miss()
        self.closed = done
        if self.strike_at is not None:
            # Require the same shot to reach the net. No second chance after a miss.
            if after.touched or after.time - self.strike_at > 3.5:
                return self._miss()
            return self._credit(0., bool(after.scores[m.team]))
        state = sim._cars[self.slot].get_state()
        if state.car_contact_cooldown_timer > 0:
            return self._miss()
        if skill == "flip_shot" and self.jump is None:
            # Confirm the turn while still on the wheels. A forward dodge
            # into a ball on the original path cannot supply the aim.
            if m.grounded and not after.touched:
                return self._credit(self.approach.correct(before, after, command))
            if not self.approach.aligned:
                return self._miss()
        if command.jump and old.grounded and not m.grounded and state.has_jumped and self.jump is None:
            self.jump = after.time
        if command.jump and not old.grounded and before.flip_available and not after.flip_available:
            if state.has_double_jumped and not state.has_flipped:
                self.double = after.time
            if state.has_flipped and self.flip is None:
                self.flip = after.time
                torque = state.flip_rel_torque
                self.forward = torque.y > .5
                toward = self.side * (m.vel[0] - old.vel[0]) > 130
                self.diagonal = toward and self.forward and abs(torque.x) > .35
                self.lateral = toward and abs(torque.x) > .8 and abs(torque.y) < .3
        if skill in ("diagonal_flip", "dodge"):
            return self._landing(after)
        if skill == "catch":
            hit = state.ball_hit_info
            contact = hit.is_valid and hit.tick_count_when_hit >= sim._arena.tick_count - 2
            return self._catch(before, after, command, contact)
        if command.boost and old.boost > m.boost:
            self.boosted += dt
            if not m.grounded and state.rot_mat.up.z < -.65:
                self.inverted += dt
        if skill in ("double_jump", "fast_aerial"):
            return self._rise(after)
        if skill in ("air_roll_shot", "reverse_aerial") and command.roll and not m.grounded and not after.touched:
            axis = state.rot_mat.forward.as_tuple()
            self.roll += dt * sum(a * b for a, b in zip(axis, m.angular))
        if skill in ("air_roll_shot", "reverse_aerial") and m.grounded:
            return self._miss()
        if skill in ("wall_shot", "doomsee", "ceiling_shot"):
            if m.grounded and (self.detached or self.jump is not None):
                return self._miss()
            # Look at the support surface immediately before launch. A jump
            # on the first decision still counts, a later floor jump cannot.
            x, y, z = old.pos
            surface = ((skill == "wall_shot" and abs(x) > 4050 and z > 280)
                       or (skill == "doomsee" and m.direction * y > 5070 and z > 280)
                       or (skill == "ceiling_shot" and z > 2000))
            if old.grounded:
                if not surface:
                    return self._miss()
                self.wall = True
            if self.wall and not m.grounded and not state.has_jumped and after.flip_available:
                self.detached = True
            if (skill == "wall_shot" and not after.touched and self.jump is not None
                    and not m.grounded and self.flip is None and command.pitch > .5):
                self.turned_in |= self.side * (cos(old.yaw) - cos(m.yaw)) > .02
        return self._shot(before, after, state)

    def _landing(self, frame):
        m = frame.me
        if frame.touched or frame.time > 2.3 or (self.jump is None and frame.time > .65):
            return self._miss()
        if self.jump is None:
            return 0., False
        if self.flip is None:
            return self._miss() if m.grounded or frame.time - self.jump > .48 else self._credit(.08)
        if not (self.diagonal if self.skill == "diagonal_flip" else self.lateral):
            return self._miss()
        travel = self.side * (m.pos[0] - self.start.me.pos[0])
        if not m.grounded:
            if self.landed:
                return self._miss()
            return self._credit(.27 + .24 * min(1., max(0., travel / 300)))
        if (travel < 175 or m.pos[2] > 35 or abs(m.pitch) > .24 or abs(m.roll) > .28
                or m.vel[1] * m.direction < 500 or m.direction * sin(m.yaw) < .62):
            return self._miss()
        self.landed += 1
        return self._credit(.73, self.landed >= 2)

    def _catch(self, before, frame, command, contact):
        m = frame.me
        if self.caught_at is None:
            if not frame.touched:
                self.approaching |= abs(command.throttle) > .03 or abs(command.steer) > .03 or command.boost
                return self._miss() if frame.ball[2] < 125 else (0., False)
            if not self.approaching or before.velocity[2] > -220 or dist(before.me.vel[:2], before.velocity[:2]) > 450:
                return self._miss()
            self.caught_at = frame.time
        if (not m.grounded or m.pos[2] > 35 or not 125 <= frame.ball[2] <= 240
                or dist(m.pos[:2], frame.ball[:2]) > 114 or dist(m.vel, frame.velocity) > 430):
            return self._miss()
        held = frame.time - self.caught_at
        slip = dist(m.vel[:2], frame.velocity[:2])
        if held > 0:
            # Native touches are de-duplicated. Require a separate return,
            # then recognize continued actual contact on the roof as well.
            self.returned |= frame.touched
            self.supported = self.returned and (frame.touched or contact)
            previous = dist(before.me.vel[:2], before.velocity[:2])
            drive = abs(command.throttle) > .03 or command.boost
            # At small mismatches a fixed 10 uu/s reduction would require
            # first losing control. Count real adjustments, including lifting
            # off the throttle, never steering noise or unattended coasting.
            if (not frame.touched and (drive or self.driving or abs(command.steer) > .03)
                    and slip < previous - max(1., min(10., .25*previous))):
                self.corrections += 1
            self.driving = abs(command.throttle) > .001 or command.boost
            steady = slip < 65 and dist(m.pos[:2], frame.ball[:2]) < 40
            self.matched = self.matched + 1 if steady else 0
        # A passing rebound can briefly line up with the hood. Require
        # sustained speed matching and actual corrections between touches.
        settled = (self.corrections >= 2 and self.matched >= 6 and held >= .72 and self.supported
                   and m.direction * m.vel[1] > 260 and abs(frame.velocity[2]) < 115)
        return self._credit(.25 + (min(.33, .06 * self.matched) if self.corrections else 0.), settled)

    def _rise(self, frame):
        m = frame.me
        fast = self.skill == "fast_aerial"
        if frame.time > (1.45 if fast else 1.1) or (self.jump is not None and m.grounded):
            return self._miss()
        if self.jump is None or self.double is None:
            return self._miss() if frame.touched else self._credit(.1 if self.jump else 0.)
        if self.double - self.jump > (.4 if fast else .65) or (not fast and self.boosted):
            return self._miss()
        risen = m.pos[2] > (545 if fast else 225)
        if not frame.touched:
            return self._credit(.3 + (.2 if risen else 0.))
        lifted = not fast or (self.boosted >= .33 and m.pitch > .3 and m.vel[2] > 170)
        self.closed = True
        return self._credit(.5, bool(risen and lifted and frame.velocity[1] * m.direction > 450))

    def _shot(self, before, frame, state):
        m, skill = frame.me, self.skill
        recent = self.flip is not None and 0 <= frame.time - self.flip < .42
        if skill == "power_shot":
            prepared = (self.jump is not None and not m.grounded and hypot(*before.me.vel) > 1450
                        and abs(m.pos[0] - self.start.me.pos[0]) > 65)
        elif skill == "air_roll_shot":
            # A blind spin on the initial trajectory can still score. The
            # learner must close under power, bank toward the correct side
            # of the ball and check its spin before the collision.
            car = before.me
            lateral = ((before.ball[1] - car.pos[1]) * cos(car.yaw)
                       - (before.ball[0] - car.pos[0]) * sin(car.yaw))
            prepared = (not m.grounded and m.pos[2] > 245 and abs(self.roll) > .55
                        and self.boosted >= .13 and lateral * sin(car.roll) > 0
                        and car.direction * sin(car.yaw) > .994
                        and .55 < abs(car.roll) < 2.55 and hypot(*car.angular) < 2.5)
        elif skill == "reverse_aerial":
            prepared = (not m.grounded and m.pos[2] > 300 and self.inverted > .18 and state.rot_mat.up.z < -.65
                        and abs(self.roll) > 1 and hypot(*before.me.angular) < 4.8)
        elif skill == "flip_shot":
            prepared = recent and self.forward and self.jump is not None
        elif skill == "wall_shot":
            prepared = (self.wall and self.jump is not None and not m.grounded and m.pos[2] > 245
                        and self.turned_in and self.side * cos(before.me.yaw) < -.07
                        and abs(m.pos[0]) > 3550 and frame.time < 1.65)
        elif skill == "hook_shot":
            prepared = (m.grounded and m.pos[2] < 35 and self.jump is None and hypot(*m.vel[:2]) > 980
                        and cos(m.yaw - self.start.me.yaw) < .85 and sin(m.yaw) * m.direction > .85)
        elif skill == "ceiling_shot":
            prepared = self.detached and self.jump is None and recent and m.pos[2] > 460
        else:  # Doomsee dish. Jump off the backboard and dodge into the ball at the post.
            prepared = (self.wall and self.jump is not None and recent and not m.grounded
                        and m.direction * m.pos[1] > 4310 and abs(m.pos[0]) < 1130)
        if not frame.touched:
            if not prepared:
                return self._credit(.08 if self.jump or self.roll else 0.)
            gap = dist(m.pos, frame.ball)
            return self._credit(.13 + .19 * max(0., 1 - gap / 1000))
        if not prepared:
            return self._miss()
        forward = m.direction * frame.velocity[1]
        if skill == "power_shot" and (hypot(*frame.velocity) < 2050 + 530 * self.level
                                      or dist(before.velocity, frame.velocity) < 1600):
            return self._miss()
        if forward < (220 if skill == "doomsee" else 500):
            return self._miss()
        self.strike_at = frame.time
        target = frame.ball[0] + frame.velocity[0] * (5120 - m.direction * frame.ball[1]) / forward
        return self._credit(.68 if abs(target) < 800 else .42, bool(frame.scores[m.team]))
