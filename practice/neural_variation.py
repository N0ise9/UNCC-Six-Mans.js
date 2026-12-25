"""Seeded variation of practice starts, after a task places its critical actors."""
from math import atan2, cos, dist, hypot, remainder, sin, sqrt, tau

import RocketSim as rs

from arena import Frame


# These drills depend on a particular player guarding, hitting, grabbing a
# pad, faking or chasing on a known line. Other players may still reposition.
_DUELS = {"demo", "avoid_demo", "fake", "reaction", "positioning", "challenge",
          "fake_challenge", "air_bump", "boost_steal", "joint_pass"}
_BUDGETS = {"boost", "small_pads", "boost_steal", "low_boost_save"}
_GROUND = {"ground", "speed", "boost", "car_control", "powerslide", "pathing",
           "placement", "direction", "small_pads", "boost_steal"}


def _fixed(sim, slot, name, task):
    fixed = {slot}
    if name in _DUELS:
        fixed.add(getattr(task, "rival", slot ^ 1))
    if name in ("placement", "direction"):
        # The central defender closes the side opposite the scoring target.
        fixed.add(min(i for i in range(len(sim._cars)) if i % 2 != slot % 2))
    if name == "pass_play" and len(sim._cars) > 2:
        fixed.add((slot + 2) % len(sim._cars))
    if hasattr(task, "outlet"):
        fixed.add(task.outlet)
    if name == "joint_pass" and getattr(task, "breakout", False):
        # These starts already randomize the press and recovering defenders.
        fixed.update(range(1-slot % 2, len(sim._cars), 2))
    return fixed


def _learner(state, frame, name, rng):
    # Keep low/zero reserves, boost accounting, jump status, initial speed
    # and the precise geometry of catches, airborne starts and wall setups.
    changed = name not in _BUDGETS and state.boost > 20
    if changed:
        state.boost = rng.uniform(max(20., state.boost * .85), min(100., state.boost * 1.10))
    if name not in _GROUND:
        return changed
    x, y, _ = frame.me.pos
    tx, ty = frame.ball[:2]
    if name == "small_pads":
        tx, ty = 0., y + frame.me.direction * 900
    elif name == "boost_steal":
        tx, ty = (3072. if x > 0 else -3072.), frame.me.direction * 4096.
    # Move the heading slightly farther off the approach line. Preserve
    # speed and do not accidentally align a passive drive with its target.
    yaw = frame.me.yaw
    error = remainder(yaw - atan2(ty - y, tx - x), tau)
    yaw += (1 if error >= 0 else -1) * rng.uniform(.015, .075)
    speed = hypot(*frame.me.vel[:2])
    state.rot_mat = rs.Angle(yaw=yaw).as_rot_mat()
    state.vel = rs.Vec(speed*cos(yaw), speed*sin(yaw), 0.)
    return True


def _support(state, i, positions, ball, pads, rng):
    x, y, z = positions[i]
    if z > 30:
        return False
    # Make an earlier or later challenge, a lateral cut or a retreat.
    # Preserve which side of the ball each supporting car started on.
    for _ in range(5):
        px, py = x + rng.uniform(-540, 540), y + rng.uniform(-525, 525)
        if (abs(px) > 3520 or abs(py) > 4650 or abs(px) + abs(py) > 7350
                or (py - ball[1]) * (y - ball[1]) < 0
                or hypot(px - ball[0], py - ball[1]) < 1150
                or any(j != i and dist((px, py, z), pos) < 700 for j, pos in enumerate(positions))
                or any(hypot(px - ax, py - ay) < 230 for ax, ay in pads)):
            continue
        yaw = atan2(ball[1] - py, ball[0] - px)
        yaw += rng.choice((0., 0., .85, -.85, 2.85)) + rng.uniform(-.25, .25)
        # Keep pressure proportional to the space in the original lesson.
        pace = hypot(state.vel.x, state.vel.y)
        speed = rng.uniform(.55 * pace, min(1450., pace + 360.))
        positions[i] = px, py, z
        state.pos = rs.Vec(px, py, z)
        state.vel = rs.Vec(speed*cos(yaw), speed*sin(yaw), 0.)
        state.rot_mat = rs.Angle(yaw=yaw).as_rot_mat()
        state.boost = rng.uniform(8, 90)
        return True
    return False


def _speed_race(sim, slot, frame, pads):
    """Keep random challengers, but give a full-speed approach a race to win."""
    # Speed always launches at 820 uu/s. Over a straight boosted run in
    # RocketSim it covers ~875 uu less than a car already at 2300. Project
    # the rolling ball to that intercept, leaving room for nose contact.
    me, (bx, by, _), (_, vy, _) = frame.me, frame.ball, frame.velocity
    d = me.direction
    cap, reach = rs.RLConst.CAR_MAX_SPEED, 150.
    eta = (hypot(bx - me.pos[0], by - me.pos[1]) - reach + 875) / (cap - d * vy)
    _space_challengers(sim, slot, pads, d, bx, by + vy * eta, eta)


def _boost_race(sim, slot, frame, pads):
    """Keep a one-decision first-touch margin for a budgeted ground run."""
    me, (bx, by, _), (_, vy, _) = frame.me, frame.ball, frame.velocity
    d = me.direction
    # The limited burst reaches about 1420 uu/s after steering. Budget
    # 130 uu to accelerate and 150 uu of nose reach. Friction reduces the
    # ball's mean speed to about 72% during this rolling approach.
    eta = (hypot(bx-me.pos[0], by-me.pos[1]) + 130 - 150) / (1420 - .72*d*vy)
    _space_challengers(sim, slot, pads, d, bx, by + .72*vy*eta, eta)


def _ground_race(sim, slot, frame, pads):
    """Leave time to line up a rolling shot before the closest challenge."""
    bx, by, _ = frame.ball
    vx, vy, _ = frame.velocity
    state = sim._cars[slot].get_state()
    x, y = state.pos.x, state.pos.y
    heading = atan2(state.vel.y, state.vel.x)
    speed = hypot(state.vel.x, state.vel.y)
    # RocketSim runs entering at 450-850 uu/s and driving to ~1650 need
    # extra acceleration time and about 0.2 s per radian of initial turn.
    # Include 0.05 s for the final cut and project through rolling friction.
    eta = hypot(bx-x, by-y) / 1650.
    for _ in range(4):
        tx, ty = bx + .76*vx*eta, by + .76*vy*eta
        turn = abs(remainder(atan2(ty-y, tx-x) - heading, tau))
        eta = (hypot(tx-x, ty-y) - 150.) / 1650. + .47 - speed/3000. + .2*turn
    _space_challengers(sim, slot, pads, frame.me.direction, tx, ty, eta)


def _pathing_race(sim, slot, frame, pads):
    """Estimate a boosted intercept of the crossing ball, including the initial turn."""
    bx, by, _ = frame.ball
    vx, vy, _ = frame.velocity
    speed = max(1., hypot(vx, vy))
    # Use the actual varied heading. The saved frame predates the yaw change.
    state = sim._cars[slot].get_state()
    x, y = state.pos.x, state.pos.y
    cap = rs.RLConst.CAR_MAX_SPEED
    # A straight boosted launch from 960 uu/s loses about 755 uu accelerating
    # to the cap in RocketSim. Allow 150 uu of reach at nose contact.
    eta = (hypot(bx-x, by-y) + 755 - 150) / cap
    for _ in range(5):
        # During the first two seconds these starts lose about 250 uu/s
        # per second to floor friction until rolling. Refine both axes as
        # the projected crossing point moves farther across the car's path.
        travel = eta * max(.7, 1 - 125 * eta / speed)
        tx, ty = bx + vx * travel, by + vy * travel
        gap = max(1., hypot(tx-x, ty-y))
        closing = ((tx-x) * state.vel.x + (ty-y) * state.vel.y) / gap
        # Approximate the first second's loss of forward motion to steering.
        turn = max(0., 960 - closing)
        eta = (gap + 755 + turn - 150) / cap
    _space_challengers(sim, slot, pads, frame.me.direction, tx, ty, eta)


def _powerslide_race(sim, slot, frame, pads):
    """Allow for braking and redirecting momentum across the varied entry speeds."""
    state = sim._cars[slot].get_state()
    bx, by, _ = frame.ball
    vx, vy, _ = frame.velocity
    x, y = state.pos.x, state.pos.y
    # The initial velocity follows the varied heading, before any steering.
    turn = abs(remainder(atan2(by-y, bx-x) - atan2(state.vel.y, state.vel.x), tau))
    # Fit to unopposed compact RocketSim pivots at 1,100–1,300 uu/s.
    # Higher entry momentum takes longer to redirect. The slow ball rolls
    # about 72.5% of its constant-velocity distance over these turns.
    lost = 1290. + 670.*turn + .45*(hypot(state.vel.x, state.vel.y) - 1200.)
    cap, reach = rs.RLConst.CAR_MAX_SPEED, 150.
    eta = (hypot(bx-x, by-y) + lost - reach) / cap
    for _ in range(3):
        tx, ty = bx + .725*vx*eta, by + .725*vy*eta
        eta = (hypot(tx-x, ty-y) + lost - reach) / cap
    _space_challengers(sim, slot, pads, frame.me.direction, tx, ty, eta)


def _space_challengers(sim, slot, pads, d, bx, target, eta):
    cap, reach = rs.RLConst.CAR_MAX_SPEED, 150.
    for i in range(1 - slot % 2, len(sim._cars), 2):
        car = sim._cars[i]
        state = car.get_state()
        x, y = state.pos.x, state.pos.y
        dx, dy = bx - x, target - y
        gap = hypot(dx, dy)
        closing = (dx * state.vel.x + dy * state.vel.y) / max(1., gap)
        if closing <= 0:
            continue
        # Estimate how much ground the rival loses during acceleration.
        # Same-frame hits fail, so allow one decision to win the race.
        cost = 1630 - .94 * closing
        minimum = cap * (eta + 1/15) - cost + reach
        if gap >= minimum:
            continue
        # Slide only the challenger's starting depth. Keep its lane, speed,
        # heading, boost and behavior. Don't place it on a free boost pad.
        depth = d * target + (minimum**2 - dx**2)**.5
        limit = min(4650., 7350. - abs(x))
        for px, py in sorted(pads, key=lambda p: d*p[1]):
            if hypot(px-x, d*py-depth) < 230:
                depth = d*py + (230**2 - (px-x)**2)**.5
            # A crossing intercept can put the desired depth beyond the
            # corner. A clamp onto the corner boost would change the race.
            if depth > limit and hypot(px-x, d*py-limit) < 230:
                limit = d*py - (230**2 - (px-x)**2)**.5
        state.pos = rs.Vec(x, d * min(depth, limit), state.pos.z)
        car.set_state(state)


def vary(sim, slot, name, rng, drill=None):
    """Change only the starting state, never the score, controls or clock."""
    frame = sim.frame(slot)
    if frame.time != 0:
        raise ValueError("Practice variation requires a fresh start")
    if name == "kickoff" or frame.kickoff:
        # Kickoff coordinates, velocities and reserves are fixed by the game.
        return
    task = getattr(drill, "task", drill)
    fixed = _fixed(sim, slot, name, task)
    positions = [sim.frame(i).me.pos for i in range(len(sim._cars))]
    pads = [p.get_pos().as_tuple()[:2] for p in sim._arena.get_boost_pads()]
    for i, car in enumerate(sim._cars):
        if i != slot and i in fixed:
            continue
        state = car.get_state()
        if i == slot:
            if not _learner(state, frame, name, rng):
                continue
        elif not _support(state, i, positions, frame.ball, pads, rng):
            continue
        car.set_state(state)
    if name == "speed":
        _speed_race(sim, slot, frame, pads)
    elif name == "boost":
        _boost_race(sim, slot, frame, pads)
    elif name == "ground":
        _ground_race(sim, slot, frame, pads)
    elif name == "pathing":
        _pathing_race(sim, slot, frame, pads)
    elif name == "powerslide":
        _powerslide_race(sim, slot, frame, pads)
    elif name == "pass_play" and getattr(task, "collector", None) is not None:
        # Allow a timely pass and four control frames. Challengers remain
        # live throughout the run, so a late or loose ball can be stolen.
        bx, by, _ = frame.ball
        d = frame.me.direction
        runner = sim.frame(task.collector).me
        # The runner can meet a clean pass on tick 22. Budget the full
        # control interval too, not just the first contact.
        _space_challengers(sim, slot, pads, d, bx+1.6*(runner.pos[0]-bx), by+d*1000., (22+4)/15)
    elif name in ("flick", "flick_45", "flick_90", "delayed_flick"):
        # The first catch must be followed by a 0.20 s carry. Budget for
        # jump/release, a full turn at native yaw acceleration, or the
        # mandatory delay, then one dodge decision. A late flick can still
        # be challenged. Keep the defender's actual controls and velocity.
        bx, by, bz = frame.ball
        drop = sqrt(2*max(0., bz-151.)/650.)
        ticks = {"flick": 2, "flick_45": 7, "flick_90": 10, "delayed_flick": 6}[name]
        eta = drop + .20 + (ticks+1)/15
        _space_challengers(sim, slot, pads, frame.me.direction, bx, by+eta*frame.me.vel[1], eta)
    elif name in ("pacing", "control"):
        # The native drill ends on a rival touch, including during the
        # mandatory follow-through. Leave room for a clean, timely hold.
        d = frame.me.direction
        bx, by, _ = frame.ball
        gap = d*(by-frame.me.pos[1])
        eta = 1.12 + (gap-360.)/610. if name == "pacing" else 1.42 + (gap-360.)/295.
        _space_challengers(sim, slot, pads, d, bx + .75*eta*frame.velocity[0],
                           by + d*eta*(910 if name == "pacing" else 745), eta)
    sim._observe()
    if isinstance(getattr(task, "start", None), Frame):
        task.start = sim.frame(slot)
