"""Normalized controller observations shared by offline and LAN inference."""
from math import cos, sin

import numpy as np

from arena import Controls, Frame

CHANNELS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
# Score, clock, kickoff, roster, flip availability, ball, six cars and the
# nearest small and large pad. Masks distinguish unknowns from observed zeros.
WIDTH = 9 + 10 + 6 * 19 + 8
INPUTS = 2 * WIDTH
VERSION = 1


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
