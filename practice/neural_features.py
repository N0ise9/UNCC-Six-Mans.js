"""Normalized controller observations shared by offline and LAN inference."""
from math import atan2, cos, hypot, pi, sin

import numpy as np

from arena import Controls, Frame
from neural_pressure import awareness

CHANNELS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
# Score, clock, kickoff, roster, flip availability, ball, six cars and the
# nearest small and large pad. Masks distinguish unknowns from observed zeros.
LEGACY_WIDTH = 9 + 10 + 6 * 19 + 8
V2_WIDTH = LEGACY_WIDTH + 24
WIDTH = V2_WIDTH + 32
INPUTS = 2 * WIDTH
VERSION = 3
FRAME_WIDTHS = {1: LEGACY_WIDTH, 2: V2_WIDTH, VERSION: WIDTH}
# Five other-car slots follow the learner. Use the current frame's final
# two flags in each 19-value slot, in teammate then rival order.
DEMOLISHED = slice(38 + 17, 133, 19)
PRESENT = slice(38 + 18, 133, 19)
ACTOR_INPUTS = 128 + 5 * 3
FORECASTS = 9 + 5 * 3


def projection_shapes(version):
    """The only tensors that changed dimensions across controller formats."""
    width = FRAME_WIDTHS[version]
    forecasts = FORECASTS if version == VERSION else 9
    return {"trunk.0.weight": (256, 2 * width),
            "actor.weight": (24, ACTOR_INPUTS if version == VERSION else 128),
            "future.weight": (forecasts, 128), "future.bias": (forecasts,)}


def expand_projection(key, matrix, version):
    """Zero-initialize new weights and moments while preserving both time slices."""
    if matrix.shape != projection_shapes(version)[key]:
        raise ValueError("Invalid legacy projection")
    result = np.zeros(projection_shapes(VERSION)[key], dtype=matrix.dtype)
    if key == "trunk.0.weight":
        width = FRAME_WIDTHS[version]
        result.reshape(256, 2, WIDTH)[:, :, :width] = matrix.reshape(256, 2, width)
    else:
        result[tuple(slice(n) for n in matrix.shape)] = matrix
    return result


def mechanics(frame, mates, rivals):
    """Signed angles in the car's frame. All estimates use this observation alone."""
    car = frame.me
    d = car.direction
    x, y, _ = car.pos
    bx, by, z = frame.ball
    vx, vy, _ = frame.velocity
    fx, fy = cos(car.yaw), sin(car.yaw)
    forward = fx * car.vel[0] + fy * car.vel[1]
    lateral = fx * car.vel[1] - fy * car.vel[0]
    wx, wy, wz = car.angular
    gap = hypot(bx - x, by - y)

    def angle(dx, dy):
        if hypot(dx, dy) < 1:
            return 0.
        cross = fx * dy - fy * dx
        return atan2(0. if abs(cross) < 1e-4 else cross, fx * dx + fy * dy)

    def clip(v):
        return max(-1., min(1., v))

    # Estimate horizontal lead and a point behind the projected contact
    # along the shooting lane. Close-range precision matters at high speeds.
    pace = max(800., forward + min(800., 400 + 10 * car.boost))
    t = min(1.4, max(0., gap - 120) / pace)
    tx, ty = bx + vx * t, by + vy * t
    t = min(1.4, max(0., hypot(tx - x, ty - y) - 120) / pace)
    tx = min(3940., max(-3940., bx + vx * t))
    ty = min(4980., max(-4980., by + vy * t))
    gx, gy = -tx, 5120 * d - ty
    offset = min(700., .20 * hypot(tx - x, ty - y)) / max(1., hypot(gx, gy))
    direct = angle(bx - x, by - y)
    lead = angle(tx - x, ty - y)
    shot = angle(tx - x - gx * offset, ty - y - gy * offset)
    home = angle(-x, -d * 4600 - y)
    def nearest(cars):
        return min((hypot(c.pos[0] - bx, c.pos[1] - by)
                    for c in cars if not c.demolished), default=11000.)

    return (direct / pi, clip(4 * direct), clip(4 * lead), clip(4 * shot),
            clip(5 * lead - .26 * wz), clip(5 * shot - .26 * wz),
            clip(gap / 1600), clip((gap - 180) / 500), t / 1.4, clip((z - 100) / 350),
            forward / 2300, lateral / 2300, angle(*car.vel[:2]) / pi,
            car.pitch * 2 / pi, car.roll / pi, (wx * fy - wy * fx) / 6,
            (-(wx * fx + wy * fy) * cos(car.pitch) - wz * sin(car.pitch)) / 6,
            clip((nearest(mates) - gap) / 1200), clip((nearest(rivals) - gap) / 1200),
            clip(d * (by - y) / 1500), home / pi, clip(3 * home),
            clip((ty - y) * d / 1000), clip((fx * gx + fy * gy) / max(1., hypot(gx, gy))))


def observe(frame: Frame):
    me = frame.me
    d = me.direction

    def vec(v, scale):
        return (d * v[0] / scale, d * v[1] / scale, v[2] / scale)

    def relative(p):
        return vec((p[0] - me.pos[0], p[1] - me.pos[1], p[2] - me.pos[2]), 5200.)

    def distance(c):
        return sum((a - b)**2 for a, b in zip(c.pos, me.pos))

    mates, rivals = [], []
    for other in frame.others:
        (mates if other.team == me.team else rivals).append(other)
    lead = d * (frame.scores[0] - frame.scores[1])
    data = [min(1, max(-1, lead / 4)), (frame.remaining or 0.) / 300, frame.remaining is not None,
            frame.kickoff, len(mates)/2, len(rivals)/3, bool(frame.flip_available),
            frame.flip_available is not None, frame.touched, *relative(frame.ball),
            *vec(frame.velocity, 6000.), *vec(frame.spin or (0, 0, 0), 6), frame.spin is not None]

    def player(car):
        cy, sy = cos(car.yaw), sin(car.yaw)
        cp, sp = cos(car.pitch), sin(car.pitch)
        cr, sr = cos(car.roll), sin(car.roll)
        forward = (cp * cy, cp * sy, sp)
        up = (-cr * sp * cy - sr * sy, -cr * sp * sy + sr * cy, cp * cr)
        data.extend((*(vec(car.pos, 5200.) if car is me else relative(car.pos)),
                     *vec(car.vel, 2300.), *vec(forward, 1), *vec(up, 1), *vec(car.angular, 6),
                     car.boost / 100, car.grounded, car.demolished, 1))

    player(me)
    for cars, slots in ((mates, 2), (rivals, 3)):
        for car in sorted(cars, key=distance)[:slots]:
            player(car)
        data.extend([0.] * (19 * max(0, slots - len(cars))))
    for big in (False, True):
        pad = min((p for p in frame.pads if p[2] == big),
                  key=lambda p: (p[0]-me.pos[0])**2 + (p[1]-me.pos[1])**2, default=None)
        if pad:
            data.extend((d * (pad[0]-me.pos[0])/5200, d * (pad[1]-me.pos[1])/5200, pad[3]/10, 1))
        else:
            data.extend((0, 0, 0, 0))
    data.extend(mechanics(frame, mates, rivals))
    data.extend(awareness(frame, mates, rivals))
    return np.asarray(data, dtype=np.float32)


def labels(values):
    """-1 means unobserved. Steering and throttle are ternary targets."""
    result = []
    for i, channel in enumerate(CHANNELS):
        v = values.get(channel)
        if i < 5:
            result.append(1 + int(v > .33) - int(v < -.33)
                          if type(v) in (int, float) and -1 <= v <= 1 else -1)
        else:
            result.append(int(v) if type(v) is bool else -1)
    return result


def commands(indices):
    return Controls(*(float(n) - 1. for n in indices[:5]), *(bool(n) for n in indices[5:]))
