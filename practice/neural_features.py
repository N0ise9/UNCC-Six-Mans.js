"""Normalized controller observations shared by offline and LAN inference."""
from collections import deque
from math import atan2, cos, dist, hypot, pi, sin

import numpy as np

from arena import Controls, Frame
from neural_coordination import nearest_pads
from neural_field import WIDTH as FIELD_WIDTH, features as field_features
from neural_memory import BINS, EVENTS, SIZE, TRAITS, Memory
from neural_pressure import awareness
from neural_position import positioning

CHANNELS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
# Score, clock, kickoff, roster, flip availability, ball, six cars and the
# nearest small and large pad. Masks distinguish unknowns from observed zeros.
LEGACY_WIDTH = 9 + 10 + 6 * 19 + 8
V2_WIDTH = LEGACY_WIDTH + 24
V3_WIDTH = V2_WIDTH + 32
V4_WIDTH = V3_WIDTH + 27
V5_WIDTH = V4_WIDTH + 32
V6_WIDTH = V5_WIDTH + SIZE
V7_WIDTH = V6_WIDTH + 32
WIDTH = V7_WIDTH + FIELD_WIDTH + 12
INPUTS = 2 * WIDTH
VERSION = 8
FRAME_WIDTHS = {1: LEGACY_WIDTH, 2: V2_WIDTH, 3: V3_WIDTH, 4: V4_WIDTH, 5: V5_WIDTH, 6: V6_WIDTH, 7: V7_WIDTH, VERSION: WIDTH}
PLAY = slice(V5_WIDTH, V5_WIDTH + BINS * EVENTS)
PLAYERS = slice(PLAY.stop, V6_WIDTH)
POSITION = slice(V6_WIDTH, V7_WIDTH)
FIELD = slice(V7_WIDTH, V7_WIDTH + FIELD_WIDTH)
ROUTES = slice(FIELD.stop, WIDTH)
RECURRENT, KEY, VALUE = 16, 8, 12
CONTEXT_SHAPES = {
    "context.events.weight": (2 * RECURRENT, EVENTS),
    "context.player.weight": (KEY + VALUE, 19 + TRAITS),
    "context.query.weight": (KEY, 38 + RECURRENT),
    "context.merge.weight": (128, RECURRENT + 2 * VALUE),
}
_EMPTY = (0.,) * (V4_WIDTH - V3_WIDTH)

# Two one-hot fields identify a practice family and a task within that family.
# Stable positions are part of the model format. No outcome, drill seed or
# difficulty is exposed. Match play and ordinary replay observations use zeros.
_OBJECTIVES = (
    ("ground", "aerial", "wall", "recovery", "defense", "kickoff"),
    ("control", "ground_dribble", "pacing", "catch", "bounce_dribble", "ground_air"),
    ("speed", "pathing", "positioning", "car_control", "powerslide"),
    ("boost", "boost_steal", "small_pads"),
    ("air_control", "air_dribble", "fast_aerial", "reverse_aerial", "air_roll_shot"),
    ("flick", "flick_45", "flick_90", "delayed_flick", "musty_wall", "musty_ceiling"),
    ("wave_dash", "speed_flip", "half_flip", "diagonal_flip", "dodge", "double_jump"),
    ("trajectory", "backboard", "double_touch", "triple_touch", "quad_touch", "ceiling_musty_double"),
    ("direction", "placement", "power_shot", "flip_shot", "hook_shot", "chip_shoot", "doomsee"),
    ("save", "reaction", "low_boost_save", "squishy_save", "corner_clear", "backboard_clear"),
    ("fake", "demo", "avoid_demo", "challenge", "fake_challenge", "air_bump"),
    ("pass_play", "joint_pass", "receive_pass", "support_pass", "redirect"),
    ("flip_reset", "chain_reset", "ceiling_shot", "wall_shot"),
    ("wall_pinch", "ceiling_pinch", "ground_pinch", "kuxir", "pancake"),
    ("shuffle", "horse_dash", "hel_jump", "turtle", "sonic_flip", "two_wheel_drift", "stall", "pogo", "lix_jump"),
)
OBJECTIVES = {name: (V4_WIDTH + group, V4_WIDTH + 16 + index)
              for group, names in enumerate(_OBJECTIVES) for index, name in enumerate(names)}


def pass_role(drill, slot):
    return "joint_pass" if slot == drill.slot else "receive_pass" if slot == drill.outlet else "support_pass"
_HORIZON = .5
# Five other-car slots follow the learner. Use the current frame's final
# two flags in each 19-value slot, in teammate then rival order.
DEMOLISHED = slice(38 + 17, 133, 19)
PRESENT = slice(38 + 18, 133, 19)
ACTOR_INPUTS = 128 + 5 * 3 + 5
FORECASTS = 9 + 5 * 3 + 5


def projection_shapes(version):
    """The only tensors that changed dimensions across controller formats."""
    width = FRAME_WIDTHS[version]
    forecasts = FORECASTS if version >= 8 else 24 if version >= 3 else 9
    return {"trunk.0.weight": (256, 2 * width),
            "actor.weight": (24, ACTOR_INPUTS if version >= 8 else 143 if version >= 3 else 128),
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


def _controls(command):
    # A known released button is -1, held is +1 and unknown is zero. Axes
    # use separate masks so observed neutral and missing are distinguishable.
    if isinstance(command, Controls):
        return (command.throttle, command.steer, command.pitch, command.yaw, command.roll,
                2 * command.jump - 1, 2 * command.boost - 1, 2 * command.handbrake - 1,
                1., 1., 1.)
    if not command:
        return _EMPTY[:11]
    values = labels(command)
    axes = [v - 1 if v >= 0 else 0 for v in values[:5]]
    buttons = [2 * v - 1 if v >= 0 else 0 for v in values[5:]]
    return (*axes, *buttons, values[0] >= 0, values[1] >= 0, min(values[2:5]) >= 0)


class History:
    """One car's causal context. Record only actions from completed decisions."""
    __slots__ = ("frames", "jump", "fresh", "objective", "match")

    def __init__(self, objective=None, match=None):
        self.objective = OBJECTIVES[objective] if objective else ()
        self.match = match if match is not None else Memory()
        self.match.clear_play()
        self.frames = deque(maxlen=10)
        self.jump = 0.
        self.fresh = True

    def observe(self, frame, command=None, *, dtype=np.float32, encode=True):
        frames, now = self.frames, frame.time
        if frames:
            last = frames[-1]
            if (not 0 < now - last.time <= .2 or frame.me.demolished or last.me.demolished
                    or frame.me.id != last.me.id or frame.me.team != last.me.team
                    or frame.scores != last.scores or (frame.kickoff and not last.kickoff)):
                if now < last.time or frame.me.id != last.me.id or frame.me.team != last.me.team:
                    self.match.clear()
                else:
                    self.match.clear_play()
                frames.clear()
        self.fresh = not frames
        if self.fresh:
            self.jump = 0.
            if encode:
                result = observe(frame, dtype=dtype)
        else:
            while now - frames[0].time > _HORIZON + 1e-6:
                frames.popleft()
            inputs = _controls(command)
            # Signed duration since the last jump transition. Lose the
            # timer if a replay does not report the button on this tick.
            held = inputs[5]
            elapsed = abs(self.jump) if self.jump * held > 0 else 0.
            self.jump = held * min(_HORIZON, elapsed + (now - last.time))
            if encode:
                result = observe(frame, past=frames[0], controls=(*inputs, self.jump / _HORIZON), dtype=dtype)
        memory = self.match.observe(frame)
        frames.append(frame)
        if encode:
            for index in self.objective:
                result[index] = 1.
            result[V5_WIDTH:V6_WIDTH] = memory
            return result


def observe(frame: Frame, *, past=None, controls=None, dtype=np.float32):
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
    if past is not None:
        earlier = {car.id: car for car in past.others if not car.demolished}
        progress = []
    for cars, slots in ((mates, 2), (rivals, 3)):
        for car in sorted(cars, key=distance)[:slots]:
            player(car)
            if past is not None:
                # Sort by current distance, then align the old positions by
                # identity. Crossing players must not inherit each other's run.
                old = earlier.get(car.id)
                if old is None or car.demolished or car.team != old.team:
                    progress.append(0.)
                else:
                    delta = dist(old.pos, past.ball) - dist(car.pos, past.ball)
                    progress.append(max(-1., min(1., delta / (2300 * _HORIZON))))
        data.extend([0.] * (19 * max(0, slots - len(cars))))
        if past is not None:
            progress.extend([0.] * max(0, slots - len(cars)))
    pads = nearest_pads(frame)
    for pad in pads:
        if pad:
            data.extend((d * (pad[0]-me.pos[0])/5200, d * (pad[1]-me.pos[1])/5200, pad[3]/10, 1))
        else:
            data.extend((0, 0, 0, 0))
    data.extend(mechanics(frame, mates, rivals))
    data.extend(awareness(frame, mates, rivals))
    if past is None:
        data.extend(_EMPTY)
    else:
        def change(a, b, scale):
            return vec((a[0] - b[0], a[1] - b[1], a[2] - b[2]), scale)

        data.extend(controls)
        data.append((frame.time - past.time) / _HORIZON)
        data.extend(change(frame.ball, past.ball, 6000 * _HORIZON))
        data.extend(change(me.pos, past.me.pos, 2300 * _HORIZON))
        data.extend(change(me.vel, past.me.vel, 4600))
        data.extend(progress)
    data.extend((0.,) * (V6_WIDTH - V4_WIDTH))
    # Keep the v7 columns unchanged for older models. Alternative routes
    # and the rest of the visible field have separate v8 input weights.
    data.extend(positioning(frame, pads))
    data.extend(field_features(frame))
    data.extend(positioning(frame, pads, routes=True)[20:])
    return np.asarray(data, dtype=dtype)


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
