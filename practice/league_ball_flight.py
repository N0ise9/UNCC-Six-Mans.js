"""Ball forecast shared by the GPU learner and the Torch-free LAN viewer."""
import numpy as np

from ball_flight import flight
from match_policy import BASE_WIDTH


# Look for the first end-wall crossing on the way to each deadline. Testing
# just the three endpoints can mistake a rebound for a shot through the goal.
TIMES = np.arange(1, 31, dtype=np.float32)[None]/15.
DEADLINES = np.array([5, 14, 29], dtype=np.int64)
SCALE = np.array([[4100., 5200., 2050.], [8200., 10400., 2050.]], np.float32)


def _bounds(pos, ball, xp):
    """Project centers onto the arena's flat limits, including the goal opening."""
    x, y, z = (pos[..., i] for i in range(3))
    side, end, floor, ceiling = (4003., 5027., 93., 1955.) if ball else (4096., 5120., 0., 2048.)
    inside = ((abs(x) <= 800.) & (z <= 550.) if ball else (abs(x) <= 893.) & (z <= 643.))
    # Forecast only to the scoring plane for the ball. A car can drive
    # farther into the goal during an otherwise continuous play.
    depth = 5213. if ball else 6000.
    return xp.stack((xp.clip(x, -side, side),
                     xp.where(inside, xp.clip(y, -depth, depth), xp.clip(y, -end, end)),
                     xp.clip(z, floor, ceiling)), -1)


def projected(x, motion, scale, xp):
    """Use identical physical bounds for the planner and all scored paths."""
    car = x[:, None, :3]*scale[0]
    ball = car+x[:, None, 15:18]*scale[1]
    c = _bounds(car+2300.*motion[..., :3], False, xp)
    b = _bounds(ball+6000.*motion[..., 7:10], True, xp)
    return xp.concatenate(((c-car)/2300., motion[..., 3:7],
                           (b-ball)/6000., motion[..., 10:]), -1)


def car_displacement(origin, delta, xp):
    start = origin[:, :, None, :]
    return _bounds(start+delta, False, xp)-start


def _distance(x, xp):
    return xp.sqrt((x*x).sum(-1)+1.e-10)


def _pressure(x, ball, natural, other, xp):
    """Estimate approach and interception separately for allies and rivals.

    Other poses can be older than the car and ball on a half tick. Keep
    displacements relative to the same cached origin used by the car net.
    Mask absent and demolished seats before pooling either team.
    """
    if other is None:
        return [natural[..., 0]*0.]*8
    delta, error = other
    pose = x[:, BASE_WIDTH+38:BASE_WIDTH+133].reshape(len(x), 5, 19)
    live = (pose[..., 18] > .5) & (pose[..., 17] < .5)
    start = (x[:, None, BASE_WIDTH+19:BASE_WIDTH+22]+pose[..., :3])*5200.
    gap = start[:, :, None]-ball[:, None, None, :3]
    movement = delta-natural[:, None, :, :3]
    # Distance at the deadline alone would miss a car crossing the ball's
    # path much earlier. Include closest approach along the swept segment.
    progress = xp.clip(-(gap*movement).sum(-1)/(1.+(movement*movement).sum(-1)), 0., 1.)
    near = 400./(400.+_distance(gap+movement*progress[..., None], xp))
    end = 400./(400.+_distance(gap+movement, xp))
    confidence = 500./(500.+error)
    return [xp.amax((value*live[..., None])[:, team], 1)
            for team in (slice(2), slice(2, 5))
            for value in (near, near*progress, near*confidence, end)]


def inputs(x, action, base, probability, event, other, constants, xp):
    """All gate features exist at decision time. No measured futures enter."""
    times, deadlines, scale = constants
    t = times[:, deadlines]
    pos = x[:, :3]*scale[0]+x[:, 15:18]*scale[1]
    ball = xp.concatenate((pos, x[:, 18:21]*6000., x[:, BASE_WIDTH+15:BASE_WIDTH+18]*6.), 1)
    path, valid, goal = flight(ball, times, xp)
    future = path[:, deadlines]
    natural = future-ball[:, None, :6]
    physical = natural/6000.
    a, b = action[..., 7:10], base[..., 7:10]
    speed = _distance(x[:, None, 18:21], xp)+0.*a[..., 0]
    wall = xp.maximum(abs(future[..., 0])/4003., abs(future[..., 1])/5027.)
    features = [t*.5+0.*speed, speed, future[..., 2]/2050., wall,
                _distance(a-b, xp), _distance(a-physical[..., :3], xp),
                _distance(b-physical[..., :3], xp), _distance(physical[..., 3:], xp),
                *_pressure(x, ball, natural, other, xp)]
    data = xp.concatenate((probability, event[..., 4:], xp.stack(features, -1)), -1)
    # Start with the two learned paths close to evenly weighted. Trust
    # unopposed physics most on short, uncontested flights, less near
    # curved boundaries. Never extrapolate an unopposed goal through a net.
    free, own = probability[..., 0], probability[..., 1]
    safe = valid[:, deadlines] & ~goal[:, deadlines]
    wall_factor = 1.-.65*xp.clip((wall-.72)*4., 0., 1.)
    physical_share = .62*free**2*wall_factor*safe/(1.+.5*t)
    driver_share = .5+.25*own
    prior = xp.stack(((1.-physical_share)*driver_share,
                      (1.-physical_share)*(1.-driver_share), physical_share), -1)
    return data, prior, physical


def combine(action, base, physical, prior, logits, xp, trace):
    # A bounded correction avoids a single confident mistake permanently
    # switching off a source. An invalid physics continuation stays at zero.
    weight = prior*xp.exp(3.*xp.tanh(logits/3.))
    weight = weight/weight.sum(-1)[..., None]
    if trace is not None:
        trace["blend"] = weight
    ball = (action[..., 7:13]*weight[..., :1]+base[..., 7:13]*weight[..., 1:2]
            +physical*weight[..., 2:3])
    return xp.concatenate((action[..., :7], ball), -1)


def combine_numpy(weights, x, action_motion, base_motion, contact, *, trace=None, other=None):
    """Mirror the three-way blend without importing the training runtime."""
    p = np.exp(contact[..., :4]-contact[..., :4].max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    data, prior, physics = inputs(np.broadcast_to(x, (len(action_motion), len(x))),
                                  action_motion, base_motion, p, contact, other,
                                  (TIMES, DEADLINES, SCALE), np)
    hidden = data @ weights["0.weight"].T+weights["0.bias"]
    hidden /= 1.+np.exp(-np.clip(hidden, -80., 80.))
    logits = hidden @ weights["2.weight"].T+weights["2.bias"]
    motion = combine(action_motion, base_motion, physics, prior, logits, np, trace)
    return projected(x[None], motion, SCALE, np)
