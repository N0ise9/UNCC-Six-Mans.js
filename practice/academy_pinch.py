"""Airborne pinch practice. Intersect the surface in space and time, then aim."""
from dataclasses import replace
from math import atan2, copysign, cos, degrees, remainder, sin, tau

import numpy as np
import RocketSim as rs

from academy_finishing import _error, _field
from arena import Controls
from neural_air import Approach
from neural_specials import _PINCH as SKILLS, pinch_impact


# Prefer goals before recovering defenders can get back. Retain slower
# direct goals when the faster alternatives would sacrifice accuracy.
KUXIR_TARGET = 72  # 4.8 seconds at 15 Hz.


def approach(skill, level, side, uniform):
    """Vary both flight paths around a common, moving surface contact."""
    # With only half a second available, offsetting the car by 300 uu
    # perpendicular to its velocity can make even reaching the ball
    # impossible. Work backward from the shot, including the ball's fall.
    t = uniform(.33, .39) + level*uniform(0., .20)
    y = uniform(-1600., -300.) if skill == "kuxir" else uniform(-2200., 600.)
    vy = uniform(150., 320.)
    if skill in ("wall_pinch", "kuxir"):
        vx = side*uniform(20., 50.)
        x = side*4003.-vx*t
        z = uniform(540., 770.) if skill == "kuxir" else uniform(610., 990.)
        vz = uniform(-25., 145.)
        cvx, cvy = side*uniform(1400., 1560.), uniform(1010., 1190.)
        cvz = vz+level*uniform(-95., 95.)
        cx = side*(4003.-100.)-cvx*t
        cy = y+(vy-cvy)*t-80.
        cz = z+(vz-cvz)*t+level*uniform(-10., 10.)
        pitch = 0.
    else:
        ceiling = skill == "ceiling_pinch"
        contact = 1955. if ceiling else rs.RLConst.BALL_REST_Z
        vz = uniform(440., 610.) if ceiling else 0.
        z = contact-vz*t+325.*t*t if ceiling else contact
        cvy = uniform(930., 1120.)
        cvz = uniform(1550., 1750.) if ceiling else -uniform(1050., 1270.)
        x = uniform(-560., 560.)
        vx, cvx = uniform(-80., 80.)*level, uniform(-90., 90.)*level
        cx = x+(vx-cvx)*t+uniform(-9., 9.)*level
        cy = y+(vy-cvy)*t-(95. if ceiling else 125.)
        cz = contact+(-120. if ceiling else 130.)-cvz*t+325.*t*t
        pitch = atan2(cvz, cvy)
    return x, y, z, vx, vy, vz, cx, cy, cz, cvx, cvy, cvz, pitch


def _preview(frame, skill, heading, path):
    a = _field()
    for previous in a.get_cars():
        a.remove_car(previous)
    a.reset_kickoff(0)
    m = frame.me
    car = a.add_car(m.team)
    car.set_state(rs.CarState(pos=rs.Vec(*m.pos), vel=rs.Vec(*m.vel),
                              rot_mat=rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat(),
                              ang_vel=rs.Vec(*m.angular), boost=m.boost, is_on_ground=False,
                              wheels_with_contact=(False,)*4, has_jumped=True, air_time_since_jump=.25))
    a.ball.set_state(rs.BallState(pos=rs.Vec(*frame.ball), vel=rs.Vec(*frame.velocity),
                                  ang_vel=rs.Vec(*(frame.spin or (0., 0., 0.)))))
    line = Approach(heading)
    before, ball = car.get_state(), a.ball.get_state()
    for j, cmd in enumerate(path):
        car.set_controls(rs.CarControls(yaw=cmd.yaw, pitch=cmd.pitch, roll=cmd.roll, boost=cmd.boost,
                                        jump=cmd.jump))
        a.step(8)
        after = car.get_state()
        hit = after.ball_hit_info
        if hit.is_valid:
            b = a.ball.get_state()
            kuxir = skill == "kuxir"
            if not (line.aligned and m.direction*b.vel.y >= (1700. if kuxir else 1200.)
                    and pinch_impact(skill, hit, before.vel.as_tuple(), ball.vel.as_tuple(), b.vel.as_tuple())):
                return None
            error = degrees(_error(b, m.direction))
            if kuxir:
                # A legal squeeze that misses the posts can still tell us how
                # to adjust pitch and roll. Never use it as a finished shot.
                if abs(error) > 7.:
                    return abs(error)+12., False, 0
                car.set_controls(rs.CarControls())
                initial = a.blue_score if m.team == 0 else a.orange_score
                for tick in range(j+1, 90):
                    a.step(8)
                    shot = a.ball.get_state()
                    if shot.vel.y*m.direction < 0 or (abs(shot.pos.x)>2600 and abs(shot.pos.y)>3900):
                        break
                    if (a.blue_score if m.team == 0 else a.orange_score) > initial:
                        return abs(error), True, tick+1
                return abs(error)+8.+max(0., shot.pos.z-500.)/150., False, 0
            return abs(error), True, j+1
        if after.is_on_ground:
            return None
        line.observe(j == 0, before.rot_mat.as_angle().yaw, after.rot_mat.as_angle().yaw, cmd.yaw)
        before, ball = after, a.ball.get_state()


def _axis(x):
    # Match exactly how the training controller encodes analog axes.
    return float(np.float32(1.+min(1., max(-1., x))))-1.


def _candidates(duration, variant, skill):
    # Sample the launch, counter-yaw and pitch on different cycles. A
    # 120 Hz difference in impact can change the side of the squeeze.
    for j in range(variant*110, (variant+1)*110):
        k = duration+int(j % 11 == 5)
        turn = .76+.24*((.29311*j+.999) % 1.)
        brake = 1.-.99*((j*.618033) % 1.)
        delay = 20 if j % 3 != 2 else j % 8
        tilt = 0. if j < 6 else .84*((j*.424458) % 1.-.5)
        yield k, turn, brake, delay, tilt
    if skill in ("kuxir", "ground_pinch"):
        # Change the contact edge independently of alignment. A flat nose
        # can squeeze the ball too high even on a well-aimed approach.
        for j in range(204*variant, (variant+1)*204):
            turn = .73+.27*((.29311*j+.999) % 1.)
            brake = .99*((j*.618033) % 1.)+.01
            delay = 20 if j % 3 == 1 else (j//2) % 8
            tilt = 1.45*((j*.424458) % 1.-.5)
            yield duration if j % 2 else 2, turn, brake, delay, tilt, .93*sin(j*2.31) if j % 3 else 0.

    if skill == "kuxir":
        # A direct goal needs both a low exit and the right line. The
        # second sweep above can have only one turn duration.
        # Try both timings at each boost onset and vary the contact edge
        # independently. The existing shot preview must still see a goal.
        for j in range(540*variant, 540*(variant+1)):
            yield (2+j % 2, .74+.26*((.29311*j) % 1.), .01+.99*((j*.754877) % 1.),
                   (j//2) % 8, 1.8*((j*.424458) % 1.-.5), 1.9*((j*.618033) % 1.-.5))


def _strike(frame, skill, heading, approaches):
    """Dodge into the surface on the last decision of a real squeeze."""
    # Once aligned, more rotation can lose the pinch altogether. Let the
    # dodge change the impact velocity independently of the approach.
    # Sample different contact edges instead of just the nearest miss.
    best = min(approaches, key=lambda row: row[0])
    # Wall contacts are especially sensitive to the approach. Trade
    # some angular resolution for more distinct contact lines there.
    count, directions = (48, 12) if skill == "wall_pinch" else (10, 20)
    stride = max(1, (len(approaches)-count)//16)
    lines = [best, *approaches[:count], *approaches[count::stride][:16]]
    for _, tick, line in lines:
        for i in range(directions):
            angle = tau*i/directions
            path = line.copy()
            path[tick] = Controls(pitch=_axis(-cos(angle)), yaw=_axis(sin(angle)),
                                  jump=True, boost=line[tick].boost)
            preview = _preview(frame, skill, heading, path)
            if preview and preview[1] and preview[0] < best[0]:
                best = preview[0], tick, path
                if best[0] <= 1.65:
                    return path
    return best[2]


def _rank(preview, goal_ticks):
    error, _, ticks = preview
    return error > 2., max(0, ticks-goal_ticks) if error <= 2. else 0, error


def _trim(skill, frame, path):
    """Correct one control interval at a time on an otherwise legal squeeze."""
    if not path or skill not in ("wall_pinch", "ground_pinch", "kuxir"):
        return path
    heading = atan2(frame.me.vel[1], frame.me.vel[0])
    initial = _preview(frame, skill, heading, path)
    target = KUXIR_TARGET if skill == "kuxir" else 90
    if not initial or (initial[0] <= 2. and initial[2] <= target):
        return path
    best = _rank(initial, target)
    # Shifting a whole yaw or pitch pulse can lose the squeeze. Keep the
    # learned run-up and only retain changes verified by the same physics.
    for step in (1., .5, .22, .08, .035, .012, .004, .001):
        axes = ("boost", "roll", "pitch", "yaw") if step == 1. else ("roll", "pitch", "yaw")
        for axis in axes:
            for i in range(8):
                base = getattr(path[i], axis)
                changes = (not base,) if axis == "boost" else (_axis(base+step), _axis(base-step))
                for value in changes:
                    if value == base:
                        continue
                    trial = path.copy()
                    trial[i] = replace(path[i], **{axis: value})
                    forecast = _preview(frame, skill, heading, trial)
                    if forecast and forecast[1] and _rank(forecast, target) < best:
                        path, best = trial, _rank(forecast, target)
                        if not best[1] and best[2] <= 1.75:
                            return path
    return path


def aim(skill, frame, candidates, *, goal_ticks=90, alternatives=None):
    """Test an approach in isolation and adjust analog inputs near a close strike."""
    heading = atan2(frame.me.vel[1], frame.me.vel[0])
    sign = copysign(1., remainder(heading-frame.me.yaw, tau))
    best, path, line = (True, 0, float("inf")), None, None
    tried = {}
    approaches = []

    def evaluate(candidate):
        nonlocal best, path, line
        k, u, reverse, delay, pitch, roll = candidate
        turn, brake, tilt = _axis(sign*u), _axis(-sign*reverse), _axis(pitch)
        bank = _axis(sign*roll)
        key = k, turn, brake, delay, tilt, bank
        if key in tried:
            return False
        tried[key] = None
        commands = [Controls(yaw=turn if i < k else brake if i < k+2 else 0.,
                             pitch=tilt if i < 3 else 0., roll=bank if i < 3 else 0.,
                             boost=i >= delay) for i in range(12)]
        preview = _preview(frame, skill, heading, commands)
        if preview is None:
            return False
        error, valid, ticks = preview
        if frame.flip_available and valid and skill in ("ground_pinch", "wall_pinch"):
            approaches.append((error, ticks-1, commands))
        # Among shots inside the final two-degree tolerance, avoid giving
        # recovering defenders extra time. Keep a slow goal as a fallback.
        rank = _rank(preview, goal_ticks)
        if rank < best:
            best, line = rank, candidate
            if valid:
                path = commands
        return not best[1] and best[2] < 1.35

    # Refine the best transferred line before broadening the search.
    # A nearer miss on the opposite edge can lose a viable local finish.
    j = 0
    for group in (candidates, alternatives):
        if group is None:
            continue
        for candidate in group:
            if len(candidate) == 5:
                candidate = (*candidate, 0.)
            if evaluate(candidate):
                return path
            if skill in ("kuxir", "ground_pinch") and j % 2 == 0:
                k, u, brake, delay, pitch, roll = candidate
                if evaluate((k, u, brake, delay, pitch, roll+1.8*((j*.618033)%1.-.5))):
                    return path
            j += 1
        if not line:
            continue
        for step in (.22, .11, .06, .025, .01, .004, .001):
            for i in (1, 2, 4, 5):
                for delta in (step, -step):
                    adjusted = list(line)
                    adjusted[i] += delta
                    if evaluate(adjusted):
                        return path
    if approaches and best[2] > 2.:
        return _strike(frame, skill, heading, approaches)
    return path


def demonstrate(skill, frame, variant):
    heading = atan2(frame.me.vel[1], frame.me.vel[0])
    error = remainder(heading-frame.me.yaw, tau)
    wall = skill in ("wall_pinch", "kuxir")
    duration = 3 if abs(error) > (.27 if wall else .45) else 2
    path = aim(skill, frame, _candidates(duration, variant, skill),
               goal_ticks=KUXIR_TARGET if skill == "kuxir" else 90)
    if skill == "kuxir":
        path = _trim(skill, frame, path)
    if path is None:
        # Still offer an active attempt when the isolated shot failed.
        turn = copysign(1., error)
        path = [Controls(yaw=turn)]*duration + [Controls(yaw=-turn)]*2
    return path + [Controls()]*(90-len(path))
