"""Tactical forecasts for the read-only LAN observer and the Brain wire."""
import numpy as np

from league_ball_flight import _bounds
from match_policy import BASE_WIDTH


WARMUP = 64
LAYERS = dict(scene=(786, 192), states=(192, 384), read=(96, 31))
SHAPES = {key+suffix: shape for key, (a, b) in LAYERS.items()
          for suffix, shape in ((".weight", (b, a)), (".bias", (b,)))}


def _softmax(value):
    prob = np.exp(value-value.max(-1, keepdims=True))
    return prob/prob.sum(-1, keepdims=True)


def forecast(weights, x, hidden, commands, motion, logits):
    """Mirror TacticalModel on the CPU, without loading Torch into LAN."""
    def layer(key, value):
        y = value @ weights[key+".weight"].T + weights[key+".bias"]
        return y if key == "read" else y/(1.+np.exp(-np.clip(y, -80., 80.)))

    n = len(x)
    poses = x[:, BASE_WIDTH+38:BASE_WIDTH+133]
    scene = layer("scene", np.concatenate((
        x[:, :32], hidden, np.nan_to_num(commands).reshape(n, 48),
        np.isfinite(commands).reshape(n, 48), motion.reshape(n, 39),
        _softmax(logits).reshape(n, 12), poses), 1))
    states = layer("states", scene).reshape(n, 4, 96)
    raw = layer("read", states)
    ally = (poses[:, :38].reshape(n, 2, 19)[..., 18] > .5).any(1)
    raw[~ally, :, 10] = raw[~ally, :, 14] = -20.
    return scene, states, raw


def decode(raw, ball, car, sign):
    """Use the same team-oriented anchors as training, then return world positions."""
    anchors = [1, 2, 2, 2]
    car = _bounds(car[:, :, anchors]+2300.*raw[..., :3], False, np)
    ball = _bounds(ball[:, :, anchors]+6000.*raw[..., 3:6], True, np)
    errors = np.logaddexp(0., raw[..., 6:8])*(2300., 6000.)
    first = _softmax(raw[..., 8:12])
    # The second touch is conditional on a first touch by this deadline.
    second = _softmax(raw[..., 12:16])*(1.-first[..., :1])
    second[..., 0] += first[..., 0]
    possession = _softmax(raw[..., 16:19])
    # Each hazard describes one second, provided neither team scored earlier.
    # An earlier goal cannot be erased or counted again at later deadlines.
    hazard = _softmax(raw[..., 19:22])
    survived = hazard[..., 0].cumprod(-1)
    prior = np.concatenate((np.ones_like(survived[..., :1]), survived[..., :-1]), -1)
    goal = np.concatenate((survived[..., None],
                           (prior[..., None]*hazard[..., 1:]).cumsum(-2)), -1)
    opponents = _softmax(raw[..., 22:].reshape(*raw.shape[:-1], 3, 3))
    return (np.rint(car*sign).astype(int), np.rint(ball*sign).astype(int),
            np.rint(errors.clip(0., 50000.)).astype(int), first, second, possession, goal, opponents)
