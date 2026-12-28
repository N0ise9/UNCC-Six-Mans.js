"""Ball setups, timed dodges and pinches in the ordinary RocketSim field."""
from dataclasses import replace
from math import atan2, cos, dist, hypot, pi, remainder, sin, tau

import RocketSim as rs

import neural_air
import academy_finishing
from neural_trials import ground_flight
from arena import Controls


_GROUND = ("bounce_dribble", "chip_shoot", "ground_air")
_MUSTY = ("musty_wall", "musty_ceiling")
# Horizontal ball speed in km/h. Vertical speed cannot rescue a weak shot.
KUXIR_LAUNCH = 120
KUXIR_FINISH = 100


def pace(velocity):
    return hypot(velocity[0], velocity[1]) * .036


SKILLS = (*_GROUND, "redirect", "wall_pinch", *_MUSTY, "ceiling_pinch",
          "ground_pinch", "chain_reset", "kuxir")
_PINCH = ("wall_pinch", "ground_pinch", "ceiling_pinch", "kuxir")
DEMOS = ("bounce_dribble", "chip_shoot", "redirect", "wall_pinch", "ceiling_pinch", "ground_pinch",
         *_MUSTY, "ground_air", "chain_reset", "kuxir")


def _chain_proposal(frame0, rng):
    """Acquire, spend the first reset on a stall, then recenter the wheels."""
    side = 1 if frame0.me.roll > 0 else -1
    delay = rng.choice((3, 4, 5)) / 15
    spent = available = None

    def balance(frame):
        nonlocal spent, available
        me = frame.me
        if frame.flip_available and available is None:
            available = frame.time
        if available is not None and spent is None and frame.time - available >= delay - 1e-5:
            spent = frame.time
            return Controls(jump=True, roll=side, yaw=-side)
        # Damp the post-impact rotation in the car's own axes. A stall
        # arrests the descent without sending the car sideways.
        wx, wy, _ = me.angular
        spin = wx * cos(me.yaw) + wy * sin(me.yaw)
        tilt = wx * sin(me.yaw) - wy * cos(me.yaw)
        roll = remainder(pi - me.roll, tau) + .09 * spin
        pitch = (1 if cos(me.roll) < 0 else -1) * (me.pitch + .16 * tilt)
        return Controls(roll=int(roll > .12) - int(roll < -.12),
                        pitch=int(pitch > .12) - int(pitch < -.12))

    return [Controls(roll=side)] * 3 + [Controls(roll=-side)] * 2 + [balance] * 49


def _bounce_proposal(variant):
    """Pace both ground contacts against the actual bounce trajectory."""
    from neural_dribble import signals
    pace = (.610, .575, .635)[variant % 3]

    def chase(frame):
        (demand, drift, falling, rising), (offset, slip, turn), close = signals(frame, True)
        # Enter at a speed that still permits acceleration through the pop.
        # Correct the nose through contact, including a lateral rebound.
        throttle = 8*(demand + drift + pace*(rising-falling))
        steer = 4*(offset + .185*slip - .065*turn)
        return Controls(throttle=max(-1., min(1., throttle)), steer=max(-1., min(1., steer)),
                        boost=close and throttle > .92)

    return [chase] * 70


def _chip_proposal(frame0, variant):
    """Shape the first touch, then accelerate toward the actual drop."""
    power, cut = academy_finishing.chip_line(frame0, variant)
    chipped = False

    def follow(frame):
        nonlocal chipped
        chipped |= frame.touched
        car = frame.me
        pose = *car.pos[:2], car.vel[1], car.yaw, car.angular[2]
        return academy_finishing.chip_control(car.direction, pose, frame.ball, frame.velocity, power, cut, chipped)

    return [follow] * 53


class Cross(list):
    def __init__(self, pitch, trim, delay):
        super().__init__()
        self.aim = (pitch, trim, delay)


def preview_cross(frame, side, pitch, trim, delay):
    """Forecast one airborne turn and the free ball after it using only visible state."""
    d = frame.me.direction
    heading = d*(pi/2 - .51*side)
    arena, car = academy_finishing._reset(frame)
    state = car.get_state()
    state.is_on_ground = False
    state.wheels_with_contact = (False,)*4
    state.has_jumped = True
    state.air_time_since_jump = .25
    car.set_state(state)
    turn = neural_air.Approach(heading)
    path = Cross(pitch, trim, delay)
    for i in range(16):
        old = state.rot_mat.as_angle()
        wx, wy, wz = state.ang_vel.as_tuple()
        rate = wx*sin(old.yaw) - wy*cos(old.yaw)
        yaw = remainder(heading+d*side*trim-old.yaw, tau)-.11*wz
        tilt = pitch-old.pitch-.11*rate
        cmd = (Controls(1., boost=True, jump=True) if i == delay else
               Controls(1., boost=True, yaw=max(-1., min(1., 6*yaw)),
                        pitch=max(-1., min(1., 6*tilt))))
        path.append(cmd)
        car.set_controls(academy_finishing._inputs(cmd))
        arena.step(8)
        state = car.get_state()
        if state.ball_hit_info.is_valid:
            break
        turn.observe(i == 0, old.yaw, state.rot_mat.as_angle().yaw, cmd.yaw)
    b = arena.ball.get_state()
    if not turn.aligned or not state.ball_hit_info.is_valid or d*b.vel.y <= 850:
        return path, None, False
    error = academy_finishing._error(b, d)
    result = replace(frame, ball=b.pos.as_tuple(), velocity=b.vel.as_tuple(), spin=b.ang_vel.as_tuple())
    return path, error, neural_air._on_target(result)


def _meet_cross(frame, side, variant):
    """Turn into a crossing pass, then tune lift and yaw for a clean redirected goal."""
    best, choice = pi, None
    # A near cross can need extra pitch or one more frame of free rotation
    # before spending the second jump. Keep the entire lift and turn together.
    for delay in (variant % 2, 1 - variant % 2):
        for pitch in (0., -.12, .12, -.24, .24, .36, .42, .30, .39):
            for trim in (0., .04, -.04, .08, -.08, .12, -.12, .16, -.16):
                path, error, on_target = preview_cross(frame, side, pitch, trim, delay)
                if on_target and abs(error) < best:
                    best, choice = abs(error), path
                    if best < .025:
                        return choice
    return choice or path


def _cross_proposal(frame, heading, variant):
    """Use the spare jump for lift on a high pass, preserving yaw for the redirect."""
    m = frame.me
    gap = max(0., m.direction * (frame.ball[1] - m.pos[1]) - 135.)
    closing = m.direction * (m.vel[1] - frame.velocity[1])
    eta = max(.3, ((closing**2 + 2000 * gap)**.5 - closing) / 1000)
    delay = (0, 3, 2)[variant % 3]
    # Both bodies fall. Only the second jump and boost close this height gap.
    rise = frame.ball[2] - m.pos[2] - 292 * (eta - delay / 15)
    pitch = max(-.25, min(.42, rise / (500 * eta**2)))

    def intercept(now):
        if round(15 * (now.time - frame.time)) == delay:
            # Neutral rotation keeps the second jump from becoming a dodge.
            return Controls(throttle=1, boost=True, jump=True)
        car = now.me
        wx, wy, wz = car.angular
        rate = wx*sin(car.yaw) - wy*cos(car.yaw)
        # The approach faces the incoming pass. Turn through the contact
        # toward goal once the ball is within one decision of the nose.
        target = heading
        if now.time - frame.time + 1./15 >= eta:
            target = atan2(5120*car.direction - now.ball[1], -now.ball[0])
        yaw = remainder(target - car.yaw, tau) - .11*wz
        tilt = pitch - car.pitch - .11*rate
        return Controls(throttle=1, boost=True, yaw=max(-1., min(1., 6*yaw)),
                        pitch=max(-1., min(1., 6*tilt)))

    return [intercept] * 22


def _rolling_lift(variant):
    """Close on a rolling ball before committing to the airborne follow-up."""
    launch = None
    target, lead = ((900., 155.), (1150., 140.), (850., 150.))[variant % 3]

    def approach(frame):
        nonlocal launch
        m = frame.me
        x, y = frame.ball[0] - m.pos[0], frame.ball[1] - m.pos[1]
        vx, vy = frame.velocity[:2]
        gap = hypot(x, y)
        speed = m.direction * (m.vel[1] - vy)
        if launch is None and (frame.touched or gap < lead + speed / 15):
            launch = frame.time
        if launch is not None:
            # A low contact needs a shorter jump than a rising setup.
            # Accelerate through it before raising the nose.
            step = round(15 * (frame.time - launch))
            pitch = (0., -.75, -.5)[variant % 3] if step < 2 else int(step == 2)
            if variant != 1 and step == 3:
                pitch = -1
            return Controls(throttle=1, jump=step == 0, boost=True, pitch=pitch)
        eta = max(0., gap - 140) / max(200., speed)
        heading = atan2(y + vy*eta, x + vx*eta)
        angle = remainder(heading - m.yaw, tau) - .055*m.angular[2]
        return Controls(throttle=max(-1., min(1., (target - speed) / 180)),
                        steer=max(-1., min(1., angle / .18)) if gap > 215 else 0.)

    return [approach] * 60


def demonstration(name, frame0, rng, *, variant=0):
    """Propose timings for simulated verification. No outcome is assumed."""
    if name == "bounce_dribble":
        return _bounce_proposal(variant)
    if name == "chip_shoot":
        return _chip_proposal(frame0, variant)
    if name == "ground_air":
        if frame0.ball[2] < 110:
            return _rolling_lift(variant)
        # Pop on takeoff, pitch up under the ball and arrest the rotation
        # before chasing. Both subsequent touches must be earned in flight.
        return [Controls(throttle=1, jump=2 <= i < 4, boost=i >= 3,
                         pitch=1 if 2 <= i < 7 else -1 if i == 7 else 0) for i in range(40)]
    if name == "redirect":
        side = 1 if frame0.ball[0] > 0 else -1
        if side*cos(frame0.me.yaw) > 0:
            return _meet_cross(frame0, side, variant)
        heading = frame0.me.direction * (pi / 2 + (.43 if frame0.ball[0] > 0 else -.43))
        if frame0.flip_available and (variant or frame0.ball[2] - frame0.me.pos[2] > 130):
            return _cross_proposal(frame0, heading, variant)
        crossing = abs(frame0.ball[0] / frame0.velocity[0])
        delay = max(0, round(15 * crossing) - rng.randrange(4, 9))
        return neural_air.line_up(frame0, heading, [Controls(boost=i >= delay) for i in range(19)])
    if name == "chain_reset":
        return _chain_proposal(frame0, rng)
    if name == "kuxir":
        heading = atan2(frame0.me.vel[1], frame0.me.vel[0])
        if variant:
            # The pinch happens about five decisions into the approach. Turn
            # toward the velocity vector, brake yaw before contact, then trim
            # the nose. Turning away from the wall needs a longer first pulse.
            turn = neural_air.Approach(heading).turn(frame0.me)
            away = turn * frame0.me.pos[0] * frame0.me.direction > 0
            if away:
                pulses, burn = ((1, 1, -1, 0, 1), 1) if variant == 1 else ((1, 1, -1, -1, 1), 1)
            else:
                pulses, burn = ((1, 0, 0, 1, -1), 1) if variant == 1 else ((1, -1, 1, 1, -1), 0)
            return [Controls(yaw=turn * v, boost=i >= burn) for i, v in enumerate(pulses)] + [Controls()] * 85
        return neural_air.line_up(frame0, heading, [Controls(boost=4 <= i < 9) for i in range(90)])
    if name in ("wall_pinch", "ceiling_pinch", "ground_pinch"):
        delay = rng.choice((0, 0, 1, 2))
        heading = atan2(frame0.me.vel[1], frame0.me.vel[0])
        return neural_air.line_up(frame0, heading, [Controls(boost=i >= delay) for i in range(14)])
    if name in _MUSTY:
        # Leave the surface, release jump and rotate the nose down before
        # the backflip. Wall yaw changes sign with both team and wall.
        wall = name == "musty_wall"
        turn = frame0.me.direction * (1 if frame0.me.pos[0] > 0 else -1)
        dodge, burn, hold = (10, 4, 2) if wall else (8, 6, 2)
        if variant:
            # Gravity cancels in the relative height prediction. On the
            # wall, leave with a short jump and turn down a beat earlier.
            # Add one more boost pulse for a low target.
            dz = frame0.ball[2] - frame0.me.pos[2]
            vz = frame0.velocity[2] - frame0.me.vel[2]
            # Retry the adjacent timing if the predicted contact was off.
            retry = variant > 1
            if wall:
                low = dz + .7 * vz < 85
                dodge, burn, hold = 9, 7 if low != retry else 6, 1
            else:
                # An inverted jump pushes the car down from the ceiling.
                # Extend it for a deeper intercept, keeping boost through
                # the backflip so the nose can get underneath the ball.
                deep = dz + .6 * vz < -270
                hold = 3 if deep != retry else 2
                burn = 9
        return [Controls(jump=i < hold or i == dodge, boost=i < burn,
                         yaw=turn if wall and i < dodge else 0,
                         pitch=int(i == dodge or (not wall and i < dodge))) for i in range(dodge + 9)]
    raise ValueError("No proposal for this specialty drill")


def reset(sim, size, slot, skill, rng, level, *, academy=False):
    if (type(size) is not int or size not in (1, 2, 3) or len(sim._cars) != size * 2
            or type(slot) is not int or not 0 <= slot < size * 2
            or skill not in SKILLS or not 0 <= level <= 1):
        raise ValueError("Invalid specialty drill")
    if skill == "chain_reset":
        first = neural_air.reset(sim, size, slot, "flip_reset", rng, level)
        if academy:
            from academy_resets import approach
            approach(sim, slot, rng, level)
        elif level <= .2:
            # Initially keep the ball above the car long enough for the
            # stall. Both resets still start with the wheels off target.
            car = sim._cars[slot].get_state()
            ball = sim._arena.ball.get_state()
            d = 1 if slot % 2 == 0 else -1
            side = 1 if car.rot_mat.as_angle().roll > 0 else -1
            u = rng.uniform
            car.pos = rs.Vec(ball.pos.x + d * side * u(2.7, 4.7), ball.pos.y - d * u(9.4, 11.4),
                             ball.pos.z - u(269, 271))
            car.vel = rs.Vec(ball.vel.x, ball.vel.y, u(668, 670))
            ball.vel = rs.Vec(ball.vel.x, ball.vel.y, u(211, 213))
            car.rot_mat = rs.Angle(yaw=d*pi/2 + u(-.01, .01), pitch=u(-.04, -.02),
                                   roll=side * u(2.1, 2.12)).as_rot_mat()
            sim._cars[slot].set_state(car)
            sim._arena.ball.set_state(ball)
            sim._observe()
        drill = _Special(skill, slot)
        drill.flight = first
        drill.track_reorientation = academy
        return drill
    sim._begin(False)
    d, side = (1 if slot % 2 == 0 else -1), rng.choice((-1, 1))
    u = rng.uniform
    shift = u(-1, 1) * (20 + 280 * level)
    # Use attacking coordinates for y, including the car's starting speed.
    x, y, z = u(-600, 600), u(-950, 600), rs.RLConst.BALL_REST_Z
    vx, vy, vz = 0., u(200, 370), 0.
    cx, cy, cz = x + shift, y - u(475, 605) - 400 * level, 17
    cvx, cvy, cvz = 0., u(810, 990), 0.
    yaw, pitch, roll = d * pi / 2, 0., 0.
    if skill in _GROUND:
        if skill == "bounce_dribble":
            z, vz = u(225, 310), u(-365, -280)
            # Allow the opening bounce, pop, second drop and follow-up
            # before a challenger can reach the ball. Longer arcs need
            # a deeper start. Preserve the varied gap to the learner.
            start = .4*y - 3000 - 4*(z-260)
            y, cy = start, cy + start - y
        elif skill == "chip_shoot":
            # Start outside the goal mouth. The pop runs along the wing
            # with enough space to catch it and redirect the falling ball.
            x = (1 if x > 0 else -1) * (1110 + abs(x)*.18)
            y, cy = .5*y - 1450, cy - .5*y - 1450
        elif academy:
            # A low moving pass, timed so the grounded attacker can pop
            # it on takeoff. Driving through a stationary-height roller
            # often sends it beyond reach before the first airborne touch.
            axis = pi/2 + u(-1., 1.)*(.12+.38*level)
            pace = u(180, 400)
            closing = u(470, 560)
            eta = u(.22, .40)
            gap = 150 + eta*(closing+45)
            fall = u(-95., -15.)
            z = max(95., u(133., 140.) - eta*(fall+325.*eta))
            vz = fall + 650.*eta
            cx, cy = x-gap*cos(axis), y-gap*sin(axis)
            cvx, cvy = (pace+closing)*cos(axis), (pace+closing)*sin(axis)
            yaw = d*axis + side*u(.033, .060+.036*level)
        elif rng.random() < .6 * (1 - level):
            # A slow, rising ball can be lifted on the first jump. An
            # approach at full pace tends to knock a rolling ball away.
            cx, cy, cvy = x, y - u(240, 248), u(699, 713)
            z, vy, vz = u(124, 128), u(187, 195), u(100, 108)
        else:
            cvy += 360
        if academy and skill == "ground_air":
            vx, vy = pace*cos(axis), pace*sin(axis)
        else:
            vx = level * u(-240, 240)
        if skill == "chip_shoot":
            vx *= .3
            cx = x + vx*(y-cy)/1100. + shift*.08
    elif skill == "redirect":
        # A cross-field pass. A straight hit along its old heading cannot
        # reach the target, even in a duel with no passing partner.
        x, y, z = side * u(880, 1110), u(2410, 2900), u(570, 780)
        vx, vy, vz = -side * (u(1350, 1550) + 370 * level), u(50, 240), u(40, 190)
        cx, cy, cz = shift, y - u(575, 720) - 260 * level, z + u(-120, -35) - 180 * level
        cvy, cvz = u(880, 1020), vz
        yaw += d * side * .43
        if academy:
            # Face the source of the pass. Pick a variable arrival time
            # and allow for drag, powered flight and the lateral distance
            # spent turning onto the intercept from either starting yaw.
            yaw = d*(pi/2 - side*.51)
            t = u(.56, .66) + .055*level
            yaw_error = d*side*(1 if shift > 0 else -1)*(.162+.24*level)
            x = cx + side*(.99*abs(vx)*t + 225*t*t + 26 - 220*yaw_error + u(-9, 9)) - .08*cx
            cy = y - (cvy-vy)*t - 440*t*t - 115
            cz = z - 292*t - u(1, 23)
    elif academy and skill in _MUSTY:
        from academy_musty import approach
        wall = skill == "musty_wall"
        x, y, z, vx, vy, vz, cx, cy, cz, cvy = approach(wall, level, side, u)
        roll = side*d*pi/2 if wall else pi
    elif skill in _MUSTY:
        # A wall approach from only 305 units behind hits the ball before
        # the nose can turn down. Start with a full run-up and a target
        # just above the car's flight path when the dodge is available.
        cvy, vy = u(1680, 1720) - 220 * level, u(205, 235)
        vz = u(-125, 125) * level
        if skill == "musty_wall":
            x, z = side * (3805 + u(-95, 95) * level), u(915, 1330)
            vx = -side * (70 + u(-50, 135) * level)
            cx, cy, cz = side * 4079, y - u(1300, 1360) - 150 * level, z - 125 + shift
            roll, pitch = side * d * pi / 2, u(-.16, .24) * level
            cvz = cvy * sin(pitch)
        else:
            z, cz, roll = u(1790, 1810) - 235 * level, 2031, pi
            cy = y - u(1140, 1180) - 160 * level
    elif academy and skill in _PINCH:
        from academy_pinch import approach
        (x, y, z, vx, vy, vz, cx, cy, cz, cvx, cvy, cvz, pitch) = approach(skill, level, side, u)
        yaw = atan2(d * cvy, cvx)
    elif skill in ("wall_pinch", "kuxir"):
        y = u(-2000, -1300) if skill == "wall_pinch" else u(-650, 420)
        x, z = side * 3990, u(490, 900)
        vx, vy, vz = side * u(15, 55), u(110, 320), u(-80, 180)
        cx, cy, cz = side * (3420 - 360 * level), y - 435 - 240 * level, z + shift
        cvx, cvy, cvz = side * u(1200, 1480), u(965, 1170), vz
        if skill == "kuxir" and level <= .2:
            # A ball near the side wall with a line to the far post.
            # The first stage isolates aiming and timing the boost burst.
            x, y, z = side * u(3979, 3981), u(-740, -570), u(677, 687)
            vx, vy, vz = side * u(38, 40), u(174, 176), u(15, 17)
            cx, cy, cz = x - side * u(576, 578), y - u(405, 407), z + u(6, 8)
            cvx, cvy, cvz = side * u(1600, 1602), u(1143, 1145), vz
        yaw = atan2(d * cvy, cvx)
    else:
        ceiling = skill == "ceiling_pinch"
        if ceiling:
            z, vz = u(1780, 1820), u(530, 620)
        cz = z + (-1 if ceiling else 1) * (u(520, 605) + 315 * level)
        cy = y - 380 - 220 * level
        cvy, cvz = u(920, 1140), (1560 if ceiling else -1180)
        pitch = atan2(cvz, cvy)
    grounded = skill in _GROUND or skill in _MUSTY
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, d * y, z), vel=rs.Vec(vx, d * vy, vz)))
    drill = _Special(skill, slot)
    drill.power_pinch = academy and skill == "kuxir"
    aligned = skill == "musty_wall" or (academy and skill in ("ground_air", "musty_ceiling"))
    heading = yaw if aligned else yaw + level * u(-.25, .25)
    rotation = rs.Angle(yaw=heading, pitch=pitch, roll=roll).as_rot_mat()
    if skill == "chip_shoot":
        # Start approaching across the ball's line. Accelerating straight
        # into a prealigned ball cannot supply both the chip and the shot.
        drill.approach = neural_air.Approach(yaw)
        rotation = rs.Angle(yaw=yaw + side * (.27 + .23 * level)).as_rot_mat()
    elif skill in _PINCH or skill == "redirect":
        # Require aiming into the narrow contact line before the impact
        # can convert starting momentum into a shot.
        drill.approach = neural_air.Approach(yaw)
        spread = max(0., level - .2) if skill == "kuxir" else level
        rotation = neural_air.off_axis(rs.Angle(yaw=yaw, pitch=pitch).as_rot_mat(),
                                       (1 if shift > 0 else -1) * (.162 + .24 * spread))
    sim._cars[slot].set_state(rs.CarState(
        pos=rs.Vec(cx, d * cy, cz), vel=rs.Vec(cvx, d * cvy, cvz),
        rot_mat=rotation,
        boost=u(85, 100) - 26 * level, is_on_ground=grounded, wheels_with_contact=(grounded,) * 4,
        has_jumped=not grounded, air_time_since_jump=0. if grounded else .25))
    lanes = iter((-1, 1)), iter((0, -1, 1))
    for i, car in enumerate(sim._cars):
        if i == slot:
            continue
        enemy = (slot - i) % 2
        px = next(lanes[enemy]) * 2250 + u(-180, 180)
        py = d * (u(3890, 4540) if enemy else u(-4100, -3600))
        if skill == "chip_shoot" and enemy:
            # Chasing from behind avoids a head-on interception on the
            # first bounce before the learner can hit a controlled chip.
            py = -d*u(3650, 4400)
            px += 950 if px >= 0 else -950
        if academy and skill == "kuxir" and enemy:
            # Practise the long shot on a transition. A defender parked
            # on the center line can block the required goal-center angle
            # even after a perfect squeeze. Have rivals recover behind
            # the play, keeping them active and able to contest slow shots.
            py = -d*u(3400, 4250)
            px *= .62
        if skill == "bounce_dribble":
            if enemy:
                py = d * min(4550, d*py + 280)
            else:
                px += 850 if px > 0 else -850
        facing = atan2(d * y - py, x - px)
        car.set_state(rs.CarState(pos=rs.Vec(px, py, 17), boost=u(25, 80),
                                  rot_mat=rs.Angle(yaw=facing).as_rot_mat()))
    sim._observe()
    return drill


def _floor_bounce(before, after):
    return (before.velocity[2] < -100 and after.velocity[2] > 40
            and all(f.ball[2] < 100 + abs(f.velocity[2]) * .068 for f in (before, after)))


def _pinched(skill, hit, before, after):
    return pinch_impact(skill, hit, before.me.vel, before.velocity, after.velocity)


def pinch_impact(skill, hit, car, incoming, outgoing):
    # The exact 120 Hz contact point matters. At the next 15 Hz decision
    # the ball can already be hundreds of units away from the surface.
    x, _, z = hit.ball_pos.as_tuple()
    if skill == "ground_pinch":
        axis, inward, clearance = 2, 1, z
    elif skill == "ceiling_pinch":
        axis, inward, clearance = 2, -1, 2048 - z
    else:
        axis, inward, clearance = 0, -1 if x > 0 else 1, 4096 - abs(x)
    contact = hit.relative_pos_on_ball.as_tuple()[axis] * inward
    planar = hypot(*(v for i, v in enumerate(outgoing) if i != axis))
    return (hit.is_valid and 60 <= clearance <= 106 and contact > 34
            and car[axis] * inward < -425 and outgoing[axis] * inward >= -65
            and planar > 1700 and hypot(*outgoing) > hypot(*incoming) + 850
            and hypot(*outgoing) > 1.08 * hypot(*car))


class _Special:
    def __init__(self, skill, slot):
        self.skill, self.slot = skill, slot
        self.closed = self.separated = self.bounced = self.departed = False
        self.left_surface = False
        self.active = False
        self.first = self.dodge = None
        self.setup_flight = None
        self.finish_flight = None
        self.approach = None
        self.jumped = self.follow = self.lifted = False
        self.paid = 0.
        self.count = 0
        self.power_pinch = False
        self.pinched_with_dodge = False
        self.launch_speed = self.finish_speed = None
        self.track_reorientation = False
        self.rebound_up = None
        self.return_turn = 0.

    def _credit(self, value, ok=False):
        delta = max(0., value - self.paid)
        self.paid += delta
        self.closed |= ok
        return delta, ok

    def _end(self, success=False):
        self.closed = True
        return self._credit(1.2, True) if success else (0., False)

    def step(self, sim, before, after, command, done):
        if (self.closed or before.me.id != after.me.id or after.me.demolished
                or not 0 < after.time - before.time <= .068 or after.time > 6
                or after.scores[1 - after.me.team] > before.scores[1 - after.me.team]
                or any(sim.frame(i).touched for i in range(len(sim._cars)) if i != self.slot)):
            return self._end()
        self.closed = done
        if self.skill == "chain_reset":
            return self._chain(sim, before, after, command, done)
        # A seeded collision, with no control input from the learner, proves
        # nothing. Require a drive input on the ground or a flight maneuver.
        if self.skill in _GROUND:
            self.active |= bool(command.throttle or command.steer or command.jump or command.boost)
        else:
            self.active |= bool(command.boost or command.jump or command.pitch or command.roll or command.yaw)
        if after.touched and not self.active:
            return self._end()
        gap = dist(after.ball, after.me.pos)
        fresh = self.separated and after.touched and gap < 540
        if after.touched:
            self.separated = False
        elif gap > 185:
            self.separated = True
        if self.power_pinch and self.first is None and command.jump and before.flip_available:
            native = sim._cars[self.slot].get_state()
            if native.has_flipped and not after.flip_available:
                self.dodge = after.time
        if self.approach and self.first is None:
            credit = self.approach.correct(before, after, command)
            if not after.touched:
                if self.skill != "chip_shoot" and after.me.grounded:
                    return self._end()
                return self._credit(credit)
            if not self.approach.aligned:
                return self._end()
        if self.skill in _GROUND:
            if command.jump and before.me.grounded and not after.me.grounded:
                self.jumped = True
            if self.first and not after.touched:
                powered = command.boost and before.me.boost > 0
                if self.skill == "bounce_dribble":
                    # A residual analog input or airborne throttle cannot
                    # demonstrate that the driver paced the return bounce.
                    self.follow |= before.me.grounded and (command.throttle > .1 or powered)
                else:
                    self.follow |= command.throttle > 0 or powered
                if self.skill == "ground_air":
                    self.lifted |= (self.jumped and not after.me.grounded and after.me.pitch > .25
                                    and command.boost and after.me.boost < before.me.boost)
            return self._setup(before, after, fresh, gap)
        state = sim._cars[self.slot].get_state()
        if self.skill in _MUSTY:
            return self._musty(before, after, command, state, fresh)
        if self.skill == "kuxir" and self.first is not None:
            # Low pinches can skim the floor. Let physics confirm a goal
            # instead of guessing how the first bounce will affect the shot.
            if (after.touched or after.velocity[1] * after.me.direction < 0
                    or (abs(after.ball[0]) > 2600 and abs(after.ball[1]) > 3900)):
                return self._end()
            if after.scores[after.me.team] > before.scores[after.me.team]:
                self.finish_speed = pace(after.velocity)
                return self._end(not self.power_pinch or self.finish_speed >= KUXIR_FINISH)
            return 0., False
        if not fresh:
            if after.me.grounded:
                return self._end()
            return self._credit(.1 if gap < 265 else 0.)
        d = after.me.direction
        if self.skill == "redirect":
            if after.me.grounded or after.ball[2] < 200 or abs(before.velocity[0]) < 650:
                return self._end()
            a, b = before.velocity[:2], after.velocity[:2]
            if (a[0] * b[0] + a[1] * b[1] < .75 * hypot(*a) * hypot(*b)
                    and d * b[1] > 850 and neural_air._on_target(after)):
                return self._end(True)
            self.closed = True
            return self._credit(.35 if d * b[1] > 550 else .14)
        if not _pinched(self.skill, state.ball_hit_info, before, after):
            self.closed = True
            return self._credit(.18)
        if self.skill == "kuxir":
            if self.power_pinch:
                self.pinched_with_dodge = (self.dodge is not None and state.has_flipped
                                           and 0. <= after.time-self.dodge <= .201)
                self.launch_speed = pace(after.velocity)
                if not self.pinched_with_dodge or self.launch_speed < KUXIR_LAUNCH:
                    self.closed = True
                    return self._credit(.32)
            if d * after.velocity[1] < 1700:
                self.closed = True
                return self._credit(.38)
            self.first = after
            self.strike_at = after.time
            return self._credit(.5)
        elif d * after.velocity[1] < 1200:
            self.closed = True
            return self._credit(.42)
        return self._end(True)

    def _setup(self, before, after, fresh, gap):
        car, z = after.me, after.ball[2]
        forward = car.direction * after.velocity[1]
        if not fresh and not after.touched and _floor_bounce(before, after):
            self.bounced = True
            if self.first and self.skill == "ground_air":
                return self._end()
        if self.first is None:
            if not fresh:
                if (self.skill == "bounce_dribble" and self.bounced and self.active and car.grounded
                        and 185 < gap < 470 and z < 200 and gap < dist(before.me.pos, before.ball)):
                    return self._credit(.1 * (470 - gap) / 285)
                return 0., False
            if (not before.me.grounded or before.ball[2] > 215 or forward < 220
                    or after.velocity[2] < 200 or (self.skill == "bounce_dribble" and not self.bounced)):
                return self._end()
            if self.skill == "chip_shoot":
                self.setup_flight = ground_flight(after, scored=after.scores[car.team] > before.scores[car.team])
                # A rejected direct line can still score off a post. The setup
                # must need a second hit even if we let the rebound play out.
                if not self.setup_flight.scored:
                    ball = rs.BallState(pos=rs.Vec(*after.ball), vel=rs.Vec(*after.velocity),
                                        ang_vel=rs.Vec(*(after.spin or (0., 0., 0.))))
                    if academy_finishing.chip_scores(ball, car.direction):
                        self.setup_flight = replace(self.setup_flight, scored=True)
                if self.setup_flight.scored:
                    return self._end()
            self.first, self.bounced = after, False
            return self._credit(.27)
        if (self.skill != "chip_shoot" and gap > 780) or after.time - self.first.time > 3:
            return self._end()
        if not fresh:
            if (self.skill == "ground_air" and self.separated and not after.touched
                    and not car.grounded and car.pos[2] > 135 and z > car.pos[2] + 25
                    and 185 < gap < 355 and gap < dist(before.me.pos, before.ball)
                    and forward > 260 and dist(car.vel, after.velocity) < 600):
                # Close gently from below before the first and second
                # airborne contacts. Approaching alone cannot finish.
                return self._credit((.7 if self.count else .42) + .12 * (355 - gap) / 170)
            if self.skill == "bounce_dribble" and self.bounced:
                closing = car.direction * (car.vel[1] - after.velocity[1])
                if (car.grounded and z < 230 and self.separated and 185 < gap < 520
                        and 80 < closing < 720 and gap < dist(before.me.pos, before.ball)):
                    return self._credit(.4 + .22 * (520 - gap) / 335)
                return self._credit(.4)
            if self.skill == "ground_air" and not car.grounded and car.pos[2] > 145 and gap < 360:
                return self._credit(.4)
            return 0., False
        progress = car.direction * (after.ball[1] - self.first.ball[1])
        if self.skill == "chip_shoot":
            self.finish_flight = ground_flight(after, scored=after.scores[car.team] > before.scores[car.team])
            return self._end(self.follow and progress > 165 and forward > 1150
                             and dist(before.velocity, after.velocity) >= 250 and self.finish_flight.direct)
        if self.skill == "bounce_dribble":
            return self._end(self.bounced and self.follow and progress > 180 and z < 230 and car.grounded
                             and after.velocity[2] > 185 and 230 < forward < 1800)
        if (not self.lifted or car.grounded or car.pos[2] < 135 or z < car.pos[2] + 25 or forward < 260
                or dist(car.vel, after.velocity) > 950):
            return self._end()
        self.count += 1
        if self.count >= 2 and z > 350 and progress > 340:
            return self._end(True)
        return self._credit(.61)

    def _musty(self, before, after, command, state, fresh):
        m = after.me
        if not self.left_surface:
            source = abs(before.me.pos[0]) > 4040 if self.skill == "musty_wall" else before.me.pos[2] > 2000
            if not before.me.grounded or not source or after.touched:
                return self._end()
            if not m.grounded:
                self.left_surface = True
                if command.jump:
                    self.departed = True
                    return self._credit(.11)
            return 0., False
        if m.grounded or m.pos[2] < 185:
            return self._end()
        # Falling off the ceiling can preserve the flip. Count this setup
        # only once the learner starts turning its nose down in free flight.
        if not self.departed:
            if after.touched or state.has_flipped:
                return self._end()
            if (command.pitch or command.yaw) and m.pitch < before.me.pitch - .03 and m.pitch < -.08:
                self.departed = True
                return self._credit(.11)
            return 0., False
        if self.dodge is None:
            # Capture the attitude immediately before the backflip. The
            # dodge has already started rotating the car by the next frame.
            old = before.me
            nose_down = sin(old.pitch) < -.62 and cos(old.pitch) * cos(old.roll) < .12
            if (command.jump and command.pitch > .5 and before.flip_available and state.has_flipped
                    and state.flip_rel_torque.y < -.6 and nose_down):
                self.dodge = after.time
            elif state.has_flipped or after.touched:
                return self._end()
            else:
                gap = dist(m.pos, after.ball)
                if nose_down and gap < 430:
                    return self._credit(.25)
                if (after.flip_available and gap < dist(old.pos, before.ball)
                        and (command.pitch or command.yaw) and m.pitch < -.28):
                    return self._credit(.11 + .11 * min(1., -sin(m.pitch)) * max(0., 1 - gap / 1100))
                return 0., False
        if after.time - self.dodge > .54:
            return self._end()
        if fresh:
            return self._end(after.velocity[1] * m.direction > 900 and after.velocity[2] > 15
                             and hypot(*after.velocity) > hypot(*before.velocity) + 380)
        return self._credit(.49 if dist(m.pos, after.ball) < 430 else .26)

    def _chain(self, sim, before, after, command, done):
        if self.count and self.dodge is None:
            if after.me.grounded or after.me.pos[2] < 160:
                return self._end()
            if self.track_reorientation:
                # The first wheel impulse tips the car away from the ball.
                # A controlled recovery starts before spending the dodge.
                # Count only active rotation from the peak, never repeated
                # rocking or the impact itself, toward the same .18 limit.
                old = cos(before.me.roll)*cos(before.me.pitch)
                new = cos(after.me.roll)*cos(after.me.pitch)
                if self.rebound_up is None or old > self.rebound_up:
                    self.rebound_up, self.return_turn = old, 0.
                if not after.touched and (command.pitch or command.roll):
                    self.return_turn += max(0., old-new)
                self.return_turn = min(self.return_turn, max(0., self.rebound_up-new))
            if (command.jump and before.flip_available and after.flip_available is False
                    and sim._cars[self.slot].get_state().has_flipped):
                self.dodge = after.time
                self.flight = neural_air._Flight(self.slot, "flip_reset")
                if self.track_reorientation:
                    self.flight.initial_up = self.rebound_up
                    self.flight.inverted = self.return_turn
                return self._credit(.62)
            return 0., False
        if (self.count and self.track_reorientation and after.touched
                and not self.flight.separated and self.flight.contact < 0):
            return self._end()
        reward, ok = self.flight.step(sim, before, after, command, done)
        if ok:
            self.count += 1
            if self.count == 2:
                return self._end(True)
            return self._credit(.46)
        if self.flight.closed:
            return self._end()
        if self.count and self.dodge is not None:
            if reward and after.touched:
                # A separate post-dodge touch can guide the approach, but
                # only RocketSim's native wheel reset can finish the chain.
                return self._credit(.86)
            car = after.me
            gap = dist(car.pos, after.ball)
            if (self.flight.separated and not after.touched and not car.grounded
                    and 150 < gap < 380 and gap < dist(before.me.pos, before.ball)
                    and after.ball[2] > car.pos[2] + .6 * gap and cos(car.pitch) * cos(car.roll) < -.6):
                return self._credit(.62 + .18 * (380 - gap) / 230)
        return self._credit(.12 if reward else 0.)
