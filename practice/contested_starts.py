"""Seeded live possessions for the competitive Academy, in attacking coordinates.

Only the initial physics state is supplied here. Both teams own their controls
from the first decision, including the approach to the ball.
"""
from functools import lru_cache
from math import atan2, cos, hypot, pi, sin

import RocketSim as rs

from match_guard import incoming, intercept
from match_rollout import _steering_room, reset as match_reset
from neural_intercept import intercepts


AREAS = ("kickoff", "defense", "challenge", "boost", "dribble", "shooting", "aerial", "passing")


def _scene(rng, area, size, tier, pads, *, batch=None):
    """Generate scalar or batched candidates where the learner attacks +Y.

    The training tensors and independent RocketSim tests share distributions.
    Scalar draws stay lazy to preserve the existing seeded examinations.
    """
    heading, sine, cosine = (atan2, sin, cos) if batch is None else (batch.atan2, batch.sin, batch.cos)
    floor_at = max if batch is None else lambda low, y: y.clamp_min(low)
    cap_at = min if batch is None else lambda high, y: y.clamp_max(high)
    u = rng.uniform
    sign = lambda: rng.choice((-1, 1))
    wing = sign()
    # Keep the distributions overlapping. A late tier still includes a
    # retreating rival or an easy opening which should be exploited quickly.
    pressure = (tier - 1) / 6
    extra = 450 * (1 - pressure)
    ours, theirs = [], []

    def place(team, px, py, tx, ty, speed, fuel, turn=0.):
        team.append((px, py, heading(ty - py, tx - px) + turn, speed, fuel))

    z, vz = rs.RLConst.BALL_REST_Z, 0.
    if area == "defense":
        # A real shot even if every car stays out of the way. The keeper
        # starts outside its path, with time to cross into the lane.
        x, y = wing*u(240, 1900), u(-3280, -1900)
        travel = u(1.35, 1.95) + .2*(1-pressure)
        target = u(-565, 565)
        vx, vy = (target-x)/travel, (-5216-y)/travel
        z, vz = u(100, 340), u(-100, 340)
        py = u(-4700, -4140)
        px = x + vx*(py-y)/vy + sign()*u(490, 820)
        place(ours, px, py, target, -4430, u(70, 420), u(6, 77), u(-.65, .65))
        place(theirs, x + wing*u(480, 1000), y + u(490, 1140), target, -4650,
              u(580, 1270), u(9, 85), u(-.4, .4))
    elif area == "boost":
        # A small pad on the way to midfield, or the large side pad on
        # the way back inside. No car begins inside the pickup volume.
        pad_x, pad_y, big = rng.choice(pads)
        if batch is None:
            wing = 1 if pad_x >= 0 else -1
            px = pad_x + u(-340, 340) if not big else pad_x - wing*u(130, 460)
        else:
            wing = pad_x.sign()
            px = batch.where(big, pad_x-wing*u(130, 460), pad_x+u(-340, 340))
        py = pad_y - u(550, 860)
        offset = ((u(580, 880) if big else u(-160, 540)) if batch is None else
                  batch.where(big, u(580, 880), u(-160, 540)))
        x = pad_x - wing*offset
        y = pad_y + u(685, 1030)
        vx, vy = u(-150, 150), u(-155, 120)
        place(ours, px, py, pad_x, pad_y, u(490, 940), u(0, 9), sign()*u(.39, .63))
        place(theirs, x + u(-710, 710), y + u(2040, 2750) + extra, x, y,
              u(380, 890), u(20, 82), u(-.56, .56))
    elif area == "aerial":
        # Choose a reachable intercept in the air, then work backwards to
        # the launch. A ground-only approach can only meet a later bounce.
        x, y = wing*u(50, 1660), u(-1100, 1220)
        t = u(.9, 1.28)
        vx, vy, vz = u(-490, 490), u(-360, 440), u(-55, 245)
        height = u(405, 520 + 210*(t-.9)/.38)
        z = height + 325*t*t - vz*t
        tx, ty = x + vx*t, y + vy*t
        speed = u(650, 1130)
        place(ours, tx + u(-360, 360), ty - speed*t - u(60, 330), tx, ty,
              speed, u(62, 100), u(-.27, .27))
        place(theirs, tx + u(-750, 750), ty + u(1330, 2070) + extra, tx, ty,
              u(560, 1160), u(52, 100), u(-.46, .46))
    elif area == "challenge":
        x, y = wing*u(30, 1850), u(-1390, 1250)
        vx, vy = u(-215, 215), u(-135, 135)
        gap, speed = u(760, 1490), u(770, 1200)
        angle = u(-.51, .51)
        place(ours, x+gap*sine(angle), y-gap*cosine(angle), x, y,
              speed, u(17, 89), sign()*u(.2, .46))
        gap += u(-125, 180) + extra*.55
        place(theirs, x-gap*sine(angle)+u(-320, 320), y+gap*cosine(angle), x, y,
              speed+u(-130, 130), u(17, 89), u(-.38, .38))
    else:
        if area == "shooting":
            x, y = wing*u(110, 1840), u(1540, 3130)
            cross = rng.random() < .45
            vx = ((-wing*u(460, 1040) if cross else u(-275, 275)) if batch is None else
                  batch.where(cross, -wing*u(460, 1040), u(-275, 275)))
            vy, vz = u(-340, 35), u(0, 205)
            gap = u(670, 1350)
            tx = x + vx*gap/1600
            px = tx + tx*gap/(5120-y) + u(-270, 270)
            place(ours, px, y-gap, tx, y, u(410, 1140), u(8, 88), sign()*u(.18, .53))
            place(theirs, u(-920, 920), u(4010, 4550)+extra*.25, x, y,
                  u(90, 570), u(20, 94), u(-.93, .93))
        else:
            x, y = wing*u(850 if area == "passing" else 120, 1980), u(-1260, 1080)
            vx, vy = u(-155, 155), u(310, 670) if area == "dribble" else u(-80, 290)
            gap = u(440, 735)
            place(ours, x+u(-250, 250), y-gap, x, y, u(450, 860), u(15, 80), sign()*u(.28, .61))
            # A shadowing defender sometimes has its nose toward its net.
            px, py = x + u(-450, 450), y + u(1580, 2390) + extra
            retreat = rng.random() < .24
            if batch is None:
                tx, ty = (0, 5120) if retreat else (x, y)
            else:
                tx, ty = batch.where(retreat, 0., x), batch.where(retreat, 5120., y)
            place(theirs, px, py, tx, ty, u(290, 840), u(10, 92), u(-.56, .56))

    if size >= 2:
        if area == "passing":
            place(ours, -wing*u(650, 1680), y+u(410, 1300), -wing*230, 4550,
                  u(380, 840), u(18, 85), u(-.47, .47))
        else:
            place(ours, -wing*u(1580, 2700), floor_at(-4010, y-u(980, 2100)), x, y,
                  u(390, 1010), u(16, 88), u(-.49, .49))
        if area in ("defense", "shooting"):
            place(theirs, -wing*u(1470, 2560), y+u(240, 1130), x, y,
                  u(320, 960), u(20, 92), u(-.48, .48))
        else:
            place(theirs, u(-950, 950), u(3980, 4580), x, y,
                  u(130, 730), u(18, 92), u(-.92, .92))
    if size == 3:
        if area == "defense":
            place(ours, wing*u(1800, 2840), u(-4290, -3450), 0, -4460,
                  u(430, 780), u(11, 84), u(-.37, .37))
            place(theirs, u(-830, 830), u(1340, 2590), x, y, u(240, 990), u(10, 94))
        else:
            place(ours, u(-1060, 1060), floor_at(-4500, y-u(2390, 3420)), x, y,
                  u(320, 1220), u(8, 88), u(-.5, .5))
            place(theirs, -wing*u(1670, 2670), cap_at(4410, y+u(1550, 2570)), 0, y,
                  u(260, 970), u(12, 94), u(-.46, .46))
    return (x, y, z, vx, vy, vz), ours, theirs


def _clear(area, ball, ours, theirs, pads):
    x, y, _, vx, vy, _ = ball
    cars = ours + theirs
    for i, (px, py, yaw, speed, _) in enumerate(cars):
        if (abs(px) > 3650 or abs(py) > 4740 or abs(px)+abs(py) > 7250
                or hypot(x-px, y-py) < 370
                or any(hypot(cx-px, cy-py) < 410 for cx, cy, *_ in cars[:i])
                or any(hypot(cx-px, cy-py) < (265 if big else 205) for cx, cy, big in pads)):
            return False
        if i < len(ours) and area != "aerial":
            if _steering_room(x-px, y-py, vx, vy, yaw, speed) < 215:
                return False
    return True


@lru_cache(maxsize=1)
def _probe():
    return rs.Arena(rs.GameMode.SOCCAR)


def _needs_input(area, ball, primary):
    """Screen in an isolated arena before either team sees the opening.

    The coarse distance check misses bounces and turns caused by the wall.
    Coasting, holding gas or gas plus boost must not give the primary learner
    a touch in the initial three seconds. For aerials the grader independently
    requires a jump and airborne impact, so a later ground bounce is fine.
    """
    if area == "aerial":
        return True
    arena = _probe()
    for gas, boost in ((0., False), (1., False), (1., True)):
        car = arena.add_car(rs.Team.BLUE)
        try:
            arena.reset_kickoff(0)
            arena.ball.set_state(ball)
            car.set_state(primary)
            car.set_controls(rs.CarControls(throttle=gas, boost=boost))
            before = arena.blue_score, arena.orange_score
            arena.step(360)
            if car.get_state().ball_hit_info.is_valid:
                return False
            if area == "boost" and not gas and car.get_state().boost > primary.boost + .1:
                return False
            if area == "defense" and before == (arena.blue_score, arena.orange_score):
                return False
        finally:
            arena.remove_car(car)
    return True


def reset(sim, area, side, tier):
    """Set one fresh field. Rotate both teams and all velocities for Orange."""
    if (type(tier) is not int or not 1 <= tier <= 7 or type(side) is not int or side not in (0, 1)
            or area not in AREAS or (area == "passing" and len(sim._cars) < 4)):
        raise ValueError("Expected a competitive area, side and tier. Passing needs a teammate.")
    if area == "kickoff":
        match_reset(sim, area)
        return
    sim._begin(False)
    pads = sorted((*pad.get_pos().as_tuple()[:2], pad.is_big) for pad in sim._arena.get_boost_pads())
    choices = [p for p in pads if abs(p[0]) >= 990 and -2420 < p[1] <= 0]
    d = 1 - 2*side
    for _ in range(96):
        ball, ours, theirs = _scene(sim._random, area, len(sim._cars)//2, tier, choices)
        if not _clear(area, ball, ours, theirs, pads):
            continue
        x, y, z, vx, vy, vz = ball
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(d*x, d*y, z), vel=rs.Vec(d*vx, d*vy, vz)))
        for team, rows in ((side, ours), (1-side, theirs)):
            for car, (px, py, yaw, speed, fuel) in zip(sim._cars[team::2], rows, strict=True):
                angle = yaw + side*pi
                car.set_state(rs.CarState(pos=rs.Vec(d*px, d*py, 17.), boost=fuel,
                                          vel=rs.Vec(speed*cos(angle), speed*sin(angle), 0.),
                                          rot_mat=rs.Angle(yaw=angle).as_rot_mat()))
        sim._observe()
        if area == "defense":
            frame = sim.neural_frame(side)
            path = incoming(frame)
            if not path or intercept(frame.me, path)[1] > 105:
                continue
        elif area in ("boost", "dribble"):
            # The learner has time to take the pad or first controlled
            # touch. Let the rival's actual decisions decide what follows.
            frame = sim.neural_frame(side)
            hits = intercepts(frame)
            first = hits[frame.me.id].time
            margin = .10 if area == "dribble" else 0.
            if any(hits[c.id].time < first+margin for c in frame.others):
                continue
        if not _needs_input(area, sim._arena.ball.get_state(), sim._cars[side].get_state()):
            continue
        return
    raise RuntimeError(f"Could not construct a clear {area} start")
