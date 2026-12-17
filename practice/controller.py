"""Turn a selected tactic into car inputs, reevaluating the route every step."""
from math import atan2, cos, hypot, pi, sin

from arena import Car, Controls, Frame, Vec, distance


def _clip(value: float, cap: float = 1.0) -> float:
    return max(-cap, min(cap, value))


def _bearing(car: Car, point: Vec) -> float:
    angle = atan2(point[1] - car.pos[1], point[0] - car.pos[0]) - car.yaw
    return atan2(sin(angle), cos(angle))


def _flight(frame: Frame):
    """Use the game's forecast when present, otherwise approximate short bounces."""
    if frame.prediction:
        yield from frame.prediction
        return
    x, y, z = frame.ball
    vx, vy, vz = frame.velocity
    dt = 0.08
    for i in range(1, 33):
        x += vx * dt
        y += vy * dt
        z += (vz - 325 * dt) * dt
        vz -= 650 * dt
        if z < 93 or z > 1950:
            z = max(93, min(z, 1950))
            vz = -0.6 * vz if abs(vz) > 100 else 0.0
        if abs(x) > 4000:
            x, vx = _clip(x, 4000), -0.65 * vx
        if abs(y) > 5025 and (abs(x) > 800 or z > 550):
            y, vy = _clip(y, 5025), -0.65 * vy
        yield i * dt, (x, y, z)


def _intercept(frame: Frame, fast: bool) -> tuple[float, Vec]:
    car = frame.me
    speed = hypot(*car.vel[:2])
    best = 0.0, frame.ball
    for t, p in _flight(frame):
        # Reject a high ball until it is low enough for a single jump.
        if t <= 0 or p[2] > min(340, 140 + 390 * t):
            continue
        best = t, p
        heading = abs(_bearing(car, p))
        run = max(0.0, t - heading * (0.25 + speed / 7500))
        initial = max(0.0, speed * cos(heading))
        boost = min(run, car.boost / 33.3) if fast else 0.0
        # Approximate throttle acceleration up to its cap, then add boost.
        pace = initial + min(max(0.0, 1400 - initial), 660 * run)
        pace += 990 * boost * (1 - boost / (2 * run)) if run else 0.0
        if run * min(2300, pace) + 145 >= distance(car.pos, p):
            break
    return best


def _lane(frame: Frame, action: str, p: Vec) -> Vec:
    """Place off-ball targets goal-side and keep them inside the field."""
    d = frame.me.direction
    x, y, _ = p
    side = 1 if x >= 0 else -1
    if action == "cover":
        # Back post, just in front of the goal line.
        tx, ty = -side * 650, -4650 * d
    elif action == "support":
        tx, ty = _clip(0.5 * x - side * 900, 2700), _clip(y - 1900 * d, 4380)
    else:
        # Move along the line from the ball to the center of our net.
        gap = max(1, hypot(x, y + 5120 * d))
        depth = max(0, 1 - 1350 / gap)
        tx, ty = x * depth, d * max(-4800, (y * d + 5120) * depth - 5120)
    # Don't drive through the ball on the way back to defend.
    cx, cy, _ = frame.me.pos
    if (cy - y) * d > 0 and (y - ty) * d > 0 and p[2] < 210:
        crossing = cx + (tx - cx) * (y - cy) / (ty - cy)
        if abs(crossing - x) < 300:
            return x + (550 if crossing > x else -550), y - 250 * d, 0
    return tx, ty, 0


def _approach(frame: Frame, action: str, p: Vec) -> Vec:
    car = frame.me
    d = car.direction
    x, y, _ = p
    dx, dy = x - car.pos[0], y - car.pos[1]
    length = hypot(dx, dy)
    # If driving through the ball would put it into our net, arc outside
    # the ball before turning back upfield. This also applies to a challenge.
    if dy * d < -20:
        crossing = x + dx * (-5120 * d - y) / dy
        if abs(crossing) < 1100:
            side = 1 if car.pos[0] > x else -1
            return x + side * 500, y - d * 280, 0
    if action == "challenge":
        return p
    # Build up an angle from behind the intercept point. Reduce the offset
    # through contact so the car actually drives through the ball.
    goal_x, goal_y = 0, d * 5200
    if action == "strike":
        # Aim to the open side of a keeper, allowing a little for momentum.
        keepers = [c for c in frame.others if not c.demolished and c.team != car.team
                   and abs(c.pos[0]) < 1050 and c.pos[1] * d > max(3650, y * d)]
        if keepers:
            keeper = max(keepers, key=lambda c: c.pos[1] * d)
            lane = keeper.pos[0] + 0.32 * keeper.vel[0]
            goal_x = 520 if lane <= 0 else -520
    offset = min(730, 0.20 * length) if action == "strike" else min(350, 0.23 * length)
    scale = offset / max(1, hypot(x - goal_x, goal_y - y))
    return x + scale * (x - goal_x), y + scale * (y - goal_y), 0


def _ground(car: Car, target: Vec, action: str, speed_limit: float) -> Controls:
    target = _clip(target[0], 3970), _clip(target[1], 4970), target[2]
    gap = distance(car.pos, target)
    angle = _bearing(car, target)
    forward = car.vel[0] * cos(car.yaw) + car.vel[1] * sin(car.yaw)
    holding = action in ("cover", "support", "shadow")
    if holding:
        speed_limit = min(speed_limit, max(0.0, (gap - 90) * 2.0))
    # A short reverse is quicker than circling a close defensive position.
    reverse = holding and gap < 1300 and abs(angle) > 2.2
    if reverse:
        angle = angle - pi if angle > 0 else angle + pi
    speed = min(speed_limit, max(650.0, 2300 - abs(angle) * 1140))
    if reverse:
        speed = -min(950, speed)
    steer = _clip(3.7 * angle - 0.19 * car.angular[2])
    throttle = _clip((speed - forward) / 280)
    slide = abs(angle) > 1.25 and forward > 650 and not reverse
    boost = (action != "control" and car.boost > 0 and forward > -100 and speed - forward > 260
             and abs(angle) < 0.21 and gap > (1700 if holding else 320) and forward < 2240)
    return Controls(throttle=throttle, steer=-steer if reverse else steer,
                    boost=boost, handbrake=slide)


def _recover(car: Car) -> Controls:
    """Level wheels and face the direction of travel for the landing."""
    vx, vy, _ = car.vel
    wx, wy, wz = car.angular
    heading = atan2(vy, vx) - car.yaw if hypot(vx, vy) > 250 else 0
    # Pitch and roll increase around the negative right and forward axes.
    pitch_rate = wx * sin(car.yaw) - wy * cos(car.yaw)
    roll_rate = -(wx * cos(car.yaw) + wy * sin(car.yaw)) * cos(car.pitch) - wz * sin(car.pitch)
    return Controls(throttle=1.0, pitch=_clip(-3.4 * car.pitch - 0.7 * pitch_rate),
                    roll=_clip(-3 * car.roll - 0.43 * roll_rate),
                    yaw=_clip(2.3 * atan2(sin(heading), cos(heading)) - 0.65 * wz))


class Controller:
    def __init__(self):
        self.reset()

    def reset(self):
        self._jump_at = None
        self._released = False
        self._dodge = False

    def drive(self, frame: Frame, action: str) -> Controls:
        car = frame.me
        if car.demolished:
            self.reset()
            return Controls()
        if self._jump_at is not None:
            elapsed = frame.time - self._jump_at
            if elapsed < 0 or elapsed > 0.6 or (car.grounded and elapsed > 0.12):
                self.reset()
            elif elapsed < (0.055 if self._dodge else 0.20):
                return Controls(throttle=1.0, jump=True)
            elif self._dodge and elapsed < 0.23:
                if not self._released or elapsed < 0.105:
                    self._released = True
                    return Controls(throttle=1.0)
                return Controls(throttle=1.0, jump=True, pitch=-1.0)
        if not car.grounded:
            return _recover(car)

        if action in ("shadow", "support", "cover"):
            p = next((p for t, p in _flight(frame) if t >= 0.32), frame.ball)
            return _ground(car, _lane(frame, action, p), action, 1950)

        t, point = _intercept(frame, action != "control")
        target = _approach(frame, action, point)
        gap = distance(car.pos, point)
        if action == "control":
            # Match a moving ball with modest extra speed for a first touch.
            along = sum((point[i] - car.pos[i]) * frame.velocity[i] for i in (0, 1))
            pace = max(300, min(1650, 340 + along / max(gap, 1) + max(0, gap - 310)))
            return _ground(car, target, action, pace)

        speed = hypot(*car.vel[:2])
        aligned = (abs(_bearing(car, point)) < 0.19 and abs(_bearing(car, target)) < 0.28
                   and abs(car.pitch) < 0.15 and abs(car.roll) < 0.2)
        # A short or interrupted prediction can end before we can arrive.
        reachable = gap <= 165 + speed * t + 1100 * t * t
        if aligned and reachable and self._jump_at is None:
            dodge = point[2] <= 155 and speed > 780 and 0.08 <= t <= 0.18
            elevated = point[2] > 155 and 0.08 <= t <= (point[2] - 105) / 385
            if dodge or elevated:
                self._jump_at = frame.time
                self._dodge = dodge
                self._released = False
                return Controls(throttle=1.0, jump=True)
        return _ground(car, target, action, 2300)
