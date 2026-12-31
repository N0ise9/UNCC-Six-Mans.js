"""Shared forecast layout and the Torch-free, watched LAN implementation."""
import numpy as np

from league_design_cpu import DEMO, ENTITIES, PRESENT, ROLES
from league_ball_flight import car_displacement
from league_large_cpu import WIDTH
from match_policy import BASE_WIDTH


LAYERS = dict(scene=(WIDTH+22+96, 32), player=(32+64+3, 128), mix=(128, 96), read=(96, 12))
SHAPES = {k+".weight": (b, a) for k, (a, b) in LAYERS.items()}
SHAPES.update({k+".bias": (b,) for k, (_, b) in LAYERS.items()})
SCALE = np.array((180., 750., 2000.), np.float32)
SECONDS = np.array((.4, 1., 2.), np.float32)
OTHER = ENTITIES[1:]


def origins(x):
    """Starting centers in team-oriented game units. First two slots are allies."""
    pose = x[:, OTHER]
    pos = x[:, None, BASE_WIDTH+19:BASE_WIDTH+22]+pose[..., 23:26]
    valid = (pose[..., PRESENT] > .5) & (pose[..., DEMO] < .5)
    return pos*5200., valid


def predict(weights, x, hidden, commands, *, trace=None):
    """Predict other-car displacements, expected misses, and constant velocity."""
    def linear(name, a):
        return a @ np.asarray(weights[name+".weight"]).T + np.asarray(weights[name+".bias"])

    def silu(a):
        return a / (1. + np.exp(-np.clip(a, -80., 80.)))

    car = x[:, OTHER]
    roles = np.broadcast_to(ROLES[None, 1:, None], car.shape[:2]+(1,))
    pos = x[:, None, BASE_WIDTH+19:BASE_WIDTH+22]+car[..., 23:26]
    prefix = np.concatenate((np.nan_to_num(commands), np.isfinite(commands)), -1)
    scene = np.concatenate((hidden, x[:, :21], x[:, 193:194], prefix.reshape(len(x), 96)), 1)
    context = silu(linear("scene", scene))
    shared = np.broadcast_to(context[:, None], (*car.shape[:2], context.shape[1]))
    tokens = np.concatenate((car, roles, pos, shared), -1)
    h = silu(linear("player", tokens))
    mixed = silu(linear("mix", h))
    if trace is not None:
        trace.update({"cars.scene": context, "cars.player": h, "cars.mix": mixed})
    outputs = linear("read", mixed).reshape(len(x), 5, 3, 4)
    # Midpoints receive one 30 Hz slot's worth of stale external poses.
    elapsed = SECONDS[None]+x[:, 193:194]/30.
    base = car[..., None, 26:29]*(2300.*elapsed[:, None, :, None])
    delta = car_displacement(pos*5200., base+outputs[..., :3]*SCALE[:, None], np)
    error = np.logaddexp(0., outputs[..., 3])*SCALE
    return delta, error, base
