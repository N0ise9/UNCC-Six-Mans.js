"""Shared advisory planner layout and NumPy inference for the LAN observer."""
import numpy as np

from league_design_cpu import ENTITIES, PRESENT, DEMO


MODES = 3
GAIN_SCALE = .1
ERROR_SCALE = ((200., 100.), (650., 500.), (1400., 1100.))  # ball, driver
# A warmup for reporting scores, never permission to take control.
MIN_GROUPS, MIN_UPDATES = 256, 32
OLD_WIDTH = 32+8+48+51+6+5*13
GEOMETRY = 5*3+8*3
FIELD = np.array((4100., 5200., 2050.), np.float32)
OFFSET = np.array((8200., 10400., 2050.), np.float32)
GOALS = np.array(((0., -5120., 300.), (0., 5120., 300.)), np.float32)
POSITIONS = ENTITIES[1:, 23:26]
LAYERS = {
    "generate": (512+32, 128, MODES*6*8),
    "errors": (512+32+48+51, 96, 6),
    "quality": (OLD_WIDTH+GEOMETRY, 96, 2),
}


def shapes(*, legacy=False):
    from league_world_cars_cpu import SHAPES
    result = {"cars."+key: value for key, value in SHAPES.items()}
    for key, (a, b, c) in LAYERS.items():
        result.update({key+".0.weight": (b, a), key+".0.bias": (b,),
                       key+".2.weight": (c, b), key+".2.bias": (c,)})
    if legacy:
        result["quality.0.weight"] = (LAYERS["quality"][1], OLD_WIDTH)
    return result


def ready(updates, groups):
    return updates >= MIN_UPDATES and groups >= MIN_GROUPS


def counts(updates, groups):
    return dict(updates=updates, groups=groups, ready=ready(updates, groups),
                minUpdates=MIN_UPDATES, minGroups=MIN_GROUPS)


def _block(weights, key, inputs, trace):
    y = inputs @ weights[key+".0.weight"].T + weights[key+".0.bias"]
    h = y/(1.+np.exp(-np.clip(y, -80., 80.)))
    if trace is not None:
        trace[key] = h
    return h @ weights[key+".2.weight"].T + weights[key+".2.bias"]


def generate(weights, x, hidden, *, trace=None):
    inputs = np.concatenate((x[:, :32], hidden), 1)
    out = _block(weights, "generate", inputs, trace).reshape(-1, MODES, 6, 8)
    out[..., :5] = np.tanh(out[..., :5])
    out[..., 5:] = out[..., 5:] >= 0.
    return out


def _geometry(x, motion, delta, valid):
    # Forecast in a common frame centered on the driver's starting point.
    relative = x[:, POSITIONS]*valid[..., None]
    others = 5200.*relative[:, :, None]+delta
    goals = GOALS[None, :, None]-x[:, None, None, :3]*FIELD
    proximity = np.concatenate((others, 2300.*motion[:, None, :, :3],
                                np.repeat(goals, 3, axis=2)), 1)
    ball = x[:, None, None, 15:18]*OFFSET+6000.*motion[:, None, :, 7:10]
    near = 1000./(1000.+np.linalg.norm(proximity-ball, axis=-1))
    near[:, :5] *= valid[..., None]
    return np.concatenate((relative.reshape(len(x), 15), near.reshape(len(x), 24)), 1)


def other_cars(weights, x, hidden, seq, *, trace=None):
    """Share the same other-car forecast with the ball model and the planner."""
    from league_world_cars_cpu import predict
    car_weights = {k[5:]: v for k, v in weights.items() if k.startswith("cars.")}
    return predict(car_weights, x, hidden, seq, trace=trace)[:2]


def forecast(weights, x, hidden, driver, seq, motion, logits, *, trace=None, other=None):
    """Mirror the learned estimates for all options in a watched LAN frame."""
    if other is None:
        other = other_cars(weights, x, hidden, seq, trace=trace)
    delta, other_error = other
    valid = (x[:, ENTITIES[1:, PRESENT]] > .5) & (x[:, ENTITIES[1:, DEMO]] < .5)
    others = np.concatenate((delta.reshape(len(x), 5, 9)/2300., other_error/2300.,
                             valid[..., None]), -1)*valid[..., None]
    prob = np.exp(logits-logits.max(-1, keepdims=True))
    prob /= prob.sum(-1, keepdims=True)
    effect = np.concatenate((np.nan_to_num(seq).reshape(len(x), 48),
                             motion.reshape(len(x), 39), prob.reshape(len(x), 12)), 1)
    raw = _block(weights, "errors", np.concatenate((x[:, :32], hidden, effect), 1), trace)
    scale = np.logaddexp(raw, np.float32(0.)).reshape(-1, 3, 2)
    errors = scale*np.asarray(ERROR_SCALE, np.float32)
    inputs = np.concatenate((x[:, :32], driver, effect, scale.reshape(len(x), 6),
                             others.reshape(len(x), 65)), 1)
    if weights["quality.0.weight"].shape[1] != OLD_WIDTH:
        inputs = np.concatenate((inputs, _geometry(x, motion, delta, valid)), 1)
    value = _block(weights, "quality", inputs, trace)
    gain = GAIN_SCALE*value[:, 0]
    sigma = GAIN_SCALE*np.exp(.5*np.clip(value[:, 1], -10., 10.))
    return gain, sigma, errors, delta, other_error
