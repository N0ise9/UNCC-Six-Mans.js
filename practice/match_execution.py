"""Bounded match corrections. Workers sample the same distribution trained by PPO."""
from math import hypot

import numpy as np

from arena import Controls
from match_policy import HIDDEN, N

_HOLD = {"catch", "control", "ground_dribble", "bounce_dribble", "pacing"}
_SAVE = {"save", "low_boost_save", "squishy_save", "backboard_clear", "corner_clear", "reaction"}
_AIR = _SAVE | {"aerial", "fast_aerial", "air_control", "reverse_aerial", "air_roll_shot",
                "air_dribble", "ground_air", "redirect", "backboard", "wall_shot",
                "air_bump", "double_touch", "triple_touch", "quad_touch"}
_STOP = {"positioning", "defense", "fake_challenge", "driving"}
_PAD = {"boost", "boost_steal", "small_pads"}
_FLIP = {"challenge", "power_shot", "flip_shot", "kickoff", "ground", "save"}

AIM, LEAD, PACE, STEER, TIMING, PITCH, YAW, ROLL, BOOST = range(9)
AXES = 9
SIGMA = .24
HIDDEN_GAIN, PLAN_GAIN = .08, .5


def axes(f, key):
    valid = np.zeros(AXES, np.float32)
    if f.kickoff or f.me.demolished:
        return valid
    ground = f.me.grounded
    if ground:
        valid[PACE] = valid[STEER] = 1.
        valid[TIMING] = float(key in _AIR or key in _FLIP)
        valid[BOOST] = float(f.me.boost > 0 and key != "driving")
    else:
        valid[PITCH:ROLL+1] = 1.
    if key not in _PAD and key not in _STOP and key not in ("demo", "avoid_demo", "recovery"):
        valid[AIM] = valid[LEAD] = 1.
    return valid


def draw(weights, hidden, features, index, valid, rng):
    """Keep the pre-squash sample for likelihood ratios. No noise at evaluation."""
    w, b = weights[7:9]
    output = (w[:, :HIDDEN] @ (hidden*HIDDEN_GAIN) + w[:, HIDDEN+index]
              + w[:, HIDDEN+N:] @ (features*PLAN_GAIN) + b)
    mean = np.tanh(output)
    if rng is None:
        return tuple(map(float, np.tanh(mean)*valid)), None
    sample = mean + SIGMA*rng.standard_normal(AXES, dtype=np.float32)
    lp = -.5*float((((sample-mean)/SIGMA)**2*valid).sum())
    return tuple(map(float, np.tanh(sample)*valid)), (sample, valid, lp, features)


def approach(f, target, adjustment):
    """Offset the contact across the approach and lead a moving ball briefly."""
    x, y, z = target
    dx, dy = x-f.me.pos[0], y-f.me.pos[1]
    shift = 68.*adjustment[AIM]/max(100., hypot(dx, dy))
    vx, vy, vz = f.velocity
    dt = adjustment[LEAD]*min(.075, 110./max(1., hypot(vx, vy, vz)))
    return x-dy*shift+vx*dt, y+dx*shift+vy*dt, max(0., z+vz*dt)


def adjust(f, base, adjustment):
    """Always apply to the unmodified motor output. Preserve discrete button edges."""
    if adjustment is None or f.kickoff or f.me.demolished or base.jump:
        return base
    def limit(x):
        return max(-1., min(1., x))
    if f.me.grounded:
        close = hypot(f.ball[0]-f.me.pos[0], f.ball[1]-f.me.pos[1]) < 550
        pedal = limit(base.throttle+(1.25 if close else .52)*adjustment[PACE])
        steer = limit(base.steer+.16*adjustment[STEER])
        return Controls(pedal, steer, base.pitch, base.yaw, base.roll, base.jump,
                        base.boost and pedal > .55 and not f.touched, base.handbrake)
    return Controls(base.throttle, base.steer, limit(base.pitch+.24*adjustment[PITCH]),
                    limit(base.yaw+.24*adjustment[YAW]), limit(base.roll+.24*adjustment[ROLL]),
                    base.jump, base.boost and not f.touched, base.handbrake)
