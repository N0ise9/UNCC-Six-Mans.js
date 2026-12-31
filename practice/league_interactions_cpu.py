"""Shared tensor math for the GPU trainer and the NumPy-only LAN observer.

One branch per possible first hitter in the next second, plus no contact.
Each branch predicts a whole 3D path, including the time before the hit.
Only the starting scene, proposed input prefix and other *forecasts* enter.
"""
from collections import namedtuple

import numpy as np

from league_ball_flight import _bounds, SCALE
from match_policy import BASE_WIDTH


LAYERS = dict(scene=(512+21+96, 64), player=(139, 64), team=(192, 64),
              events=(64, 3*21), collision=(15, 32), redirect=(32, 3),
              branches=(167, 64), paths=(64, 9))
SHAPES = {key+suffix: shape for key, (a, b) in LAYERS.items()
          for suffix, shape in ((".weight", (b, a)), (".bias", (b,)))}
SHAPES["trust"] = (3,)
Forecast = namedtuple("Forecast", "scores probabilities events geometry offsets reference expected paths")


def evaluate(x, hidden, commands, motion, other, scale, layer, xp, trust, trace, updates):
    n = len(x)
    cat = lambda *v: xp.concatenate(v, -1)
    # All car tokens share one pose convention. At a replay midpoint the
    # cached pose of another player is relative to the cached driver.
    pose = x[:, BASE_WIDTH+19:BASE_WIDTH+133].reshape(n, 6, 19)
    origin = x[:, :3]*scale[0]
    pos = xp.concatenate((origin[:, None], (pose[:, :1, :3]+pose[:, 1:, :3])*5200.), 1)
    ball = origin+x[:, 15:18]*scale[1]
    live = (pose[..., 17] < .5) & (pose[..., 18] > .5)
    live = xp.concatenate((pose[:, :1, 17] < .5, live[:, 1:]), 1)
    mask = live[..., None]
    cmd = cat(xp.nan_to_num(commands), xp.isfinite(commands)).reshape(n, 96)
    scene = layer("scene", cat(hidden, x[:, :21], cmd))
    # The driver and allies share the first side, opponents occupy the last.
    zero = x[:, :1]*0.
    role = cat(1.+zero, zero, zero, zero, zero, zero)
    side = cat(1.+zero, 1.+zero, 1.+zero, zero, zero, zero)
    features = cat(pos/5200., pose[..., 3:], role[..., None], side[..., None],
                   (ball[:, None]-pos)/5200., x[:, None, 18:21]-pose[..., 3:6]*(2300./6000.))
    d = other[0]/2300. if other is not None else xp.broadcast_to(
        motion[:, None, :, :3]*0., (n, 5, 3, 3))
    move = xp.concatenate((motion[:, None, :, :3], d), 1).reshape(n, 6, 9)
    context = cat(scene, motion.reshape(n, 39))
    players = layer("player", cat(features, move, xp.broadcast_to(context[:, None], (n, 6, 103))))*mask
    # For each car, pool teammates excluding itself and the opposing side
    # separately. Sums encode roster size and ignore absent/demo slots.
    teams = players.reshape(n, 2, 3, 64).sum(2)
    same = xp.broadcast_to(teams[:, :, None], (n, 2, 3, 64)).reshape(n, 6, 64)
    rivals = xp.concatenate((same[:, 3:], same[:, :3]), 1)
    team = layer("team", cat(players, same-players, rivals))*mask
    raw = layer("events", team, False).reshape(n, 6, 3, 21)
    # Learned collision response is a function of incoming ball velocity,
    # car velocity, nose, roof and ball offset immediately before impact.
    geometry = xp.tanh(raw[..., 6:])
    collision = layer("collision", geometry)
    outgoing = xp.tanh(layer("redirect", collision, False))
    events = cat(raw[..., :6], outgoing, geometry[..., 3:])
    first = xp.where(mask, raw[..., 5], -1.e4)
    scores = xp.concatenate((first[:, :1]*0., first), 1)
    weights = xp.exp(scores-xp.amax(scores, 1, keepdims=True))
    probs = weights/weights.sum(1, keepdims=True)
    odds = probs[:, :, 1]
    # Slot zero uses a scene embedding and no hitter. One set of weights
    # serves every branch, independent of the ordering of each team's cars.
    actor = xp.concatenate((scene[:, None], team), 1)
    detail = xp.concatenate((events[:, :1]*0., events), 1).reshape(n, 7, 63)
    common = xp.broadcast_to(motion.reshape(n, 1, 39), (n, 7, 39))
    tag = xp.concatenate((zero, role*0.+1.), 1)
    branches = layer("branches", cat(actor, detail, common, tag[..., None]))
    offsets = xp.tanh(layer("paths", branches, False).reshape(n, 7, 3, 3))
    offsets = offsets*scale[2, :, None]
    reference = ball[:, None]+motion[..., 7:10]*6000.
    paths = _bounds(reference[:, None]+offsets, True, xp)
    expected = (odds[:, :, None, None]*paths).sum(1)
    adjusted = _bounds(reference+trust[None, :, None]*(expected-reference), True, xp)
    displacement = xp.where(trust[None, :, None] > 0., (adjusted-ball[:, None])/6000.,
                            motion[..., 7:10])
    output = cat(motion[..., :7], displacement, motion[..., 10:])
    if trace is not None:
        trace.update({"interaction."+k: v for k, v in dict(
            scene=scene, player=players, team=team, collision=collision, events=events,
            branches=branches, paths=paths, odds=odds, updates=updates).items()})
    return output, Forecast(scores, probs, events, geometry, offsets, reference, expected, paths)


# Bound the residual in game units independently at each prediction time.
CONSTANTS = np.vstack((SCALE, np.array([[1100., 3000., 5500.]], np.float32)))


def forecast(weights, updates, sx, sh, commands, motion, logits, *, trace=None, other=None):
    """Apply the very same forecast to LAN Brain, without importing torch."""
    if not updates:
        return motion, logits

    def layer(name, value, activate=True):
        y = value @ weights[name+".weight"].T + weights[name+".bias"]
        return y/(1.+np.exp(-np.clip(y, -80., 80.))) if activate else y

    out, _ = evaluate(sx, sh, commands, motion, other, CONSTANTS, layer, np,
                      weights["trust"], trace, updates)
    return out, logits
