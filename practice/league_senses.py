"""League-only, causal cues for one 15 Hz observation per seat.

Write after the regular field observation. Its player rows already match the
intercept order in every other block (two teammates, then three opponents).
113:125  Ball velocity and spin changes, then bearing and relative velocity
         along the driver's forward, right and up axes.
125:175  Five cars x ten cues about approaching the ball and this driver.
175:193  Short and long play trends, with separate evidence weights.

No action labels, simulator lookahead or knowledge of another car's inputs.
"""
import numpy as np

from match_policy import BASE_WIDTH


_RATES = tuple(1. - 2.**(-1./(seconds*15)) for seconds in (2., 30.))


def _dot(a, b):
    return (a*b).sum(-1)


def _unit(v):
    return v / _dot(v, v).clip(1., None)[..., None]**.5


def _passage(offset, closing):
    # Closest pass under constant relative velocity, not a claim that the
    # driver will hit its target. Turning, jumping and bounces can change it.
    t = (_dot(offset, closing) / _dot(closing, closing).clip(1., None)).clip(0., 1.5)
    return t/1.5, offset - t[..., None]*closing


def _measure(x, xp, cross):
    # All vectors are team-oriented. Other positions are relative to me.
    field = x[..., BASE_WIDTH:]
    me = field[..., 19:38]
    others = field[..., 38:133].reshape(*x.shape[:-1], 5, 19)
    delta, velocity = field[..., 9:12]*5200, field[..., 12:15]*6000
    own, forward, up = me[..., 3:6]*2300, me[..., 6:9], me[..., 9:12]
    axes = xp.stack((forward, cross(up, forward), up), -2)
    x[..., 119:122] = _dot(axes, _unit(delta)[..., None, :])
    x[..., 122:125] = _dot(axes, ((velocity-own)/6000)[..., None, :])

    pos, motion = others[..., :3]*5200, others[..., 3:6]*2300
    nose, roof, spin = others[..., 6:9], others[..., 9:12], others[..., 12:15]
    right = cross(roof, nose)
    offset, closing = delta[..., None, :]-pos, motion-velocity[..., None, :]
    aim, toward_me = _unit(offset), _unit(-pos)
    t, miss = _passage(offset, closing)
    approach = motion-own[..., None, :]
    near, separation = _passage(-pos, approach)
    present = others[..., 18] > .5
    live = present & (others[..., 17] < .5)
    cues = xp.stack((
        # Side and height of the ball, nose turning towards it, time and
        # signed miss to either side and above/below the car.
        _dot(right, aim), _dot(roof, aim), _dot(cross(spin, nose), aim), t,
        _dot(right, miss)/1600, _dot(roof, miss)/1600,
        # Closing speed and facing towards me, time and proximity of pass.
        _dot(approach, toward_me)/4600, _dot(nose, toward_me), near,
        400/(400 + _dot(separation, separation)**.5)), -1)
    x[..., 125:175] = (cues*live[..., None]).reshape(*x.shape[:-1], 50)

    # Spatial proxies only. A nearby speed-matched car need not have touched
    # the ball, and simultaneous control opportunities are contested.
    gaps = _dot(offset, offset)
    close = live & (gaps < 290**2) & (_dot(closing, closing) < 750**2)
    mine = (_dot(delta, delta) < 290**2) & (_dot(velocity-own, velocity-own) < 750**2)
    ours, theirs = mine | close[..., :2].any(-1), close[..., 2:].any(-1)
    pressure = live & (gaps < 900**2)
    allies = (pressure[..., :2].sum(-1) + (_dot(delta, delta) < 900**2))
    rivals = pressure[..., 2:].sum(-1)
    return xp.stack((
        xp.ones_like(me[..., 0]), me[..., 1] + field[..., 10],
        me[..., 2] + field[..., 11] > 320/5200, _dot(velocity, velocity) > 2000**2,
        mine, ours & ~theirs, theirs & ~ours,
        allies/(1 + present[..., :2].sum(-1)), rivals/present[..., 2:].sum(-1).clip(1, None)), -1)


class Senses:
    """NumPy for one live driver. Start a fresh history on each restart."""

    def __init__(self):
        self.memory = np.zeros((2, 9), np.float32)
        self.rates = np.asarray(_RATES, np.float32)[:, None]
        self.previous = None

    def write(self, x, frame):
        last = self.previous
        me = frame.me
        if (last is None or me.demolished or last.me.id != me.id or last.me.team != me.team
                or frame.scores != last.scores or frame.time < last.time
                or (frame.kickoff and not last.kickoff)):
            self.memory.fill(0.)
            last = None
        self.previous = None if me.demolished else frame
        x[113:193] = 0.
        if me.demolished:
            return
        if last is not None:
            direction = np.array((me.direction, me.direction, 1.), np.float32)
            x[113:116] = (np.asarray(frame.velocity)-last.velocity)*direction/3000
            if frame.spin is not None and last.spin is not None:
                x[116:119] = (np.asarray(frame.spin)-last.spin)*direction/6
        facts = _measure(x, np, np.cross)
        self.memory += self.rates*(facts-self.memory)
        out = x[175:193].reshape(2, 9)
        out[:] = self.memory
        out[:, 1:] /= self.memory[:, :1]
        np.clip(x[113:193], -1., 1., out=x[113:193])


class DeviceSenses:
    """Same inputs on GPU. Reset only the fields starting another play."""

    def __init__(self, cars):
        import torch
        self.torch = torch
        n, c = cars.shape[:2]
        self.memory = cars.new_zeros((n, c, 2, 9))
        self.rates = cars.new_tensor(_RATES)[:, None]
        self.previous = cars.new_zeros((n, 6))
        sides = [1]*(c//2) + [-1]*(c//2)
        self.scale = cars.new_tensor([(d/3000, d/3000, 1/3000, d/6, d/6, 1/6) for d in sides])

    def reset(self, mask):
        self.memory.masked_fill_(mask[:, None, None, None], 0.)

    def write(self, x, cars, ball):
        live = cars[..., 18] < .5
        known = self.memory[..., 0, 0] > 0.
        change = ball[:, 3:9]-self.previous
        x[..., 113:119] = change[:, None]*self.scale*known[..., None]
        self.previous.copy_(ball[:, 3:9])
        facts = _measure(x, self.torch, self.torch.linalg.cross)
        self.memory.lerp_(facts[..., None, :], self.rates)
        self.memory.mul_(live[..., None, None])
        out = x[..., 175:193].view(*x.shape[:-1], 2, 9)
        out.copy_(self.memory)
        out[..., 1:].div_(self.memory[..., :1].clamp_min(1e-8))
        x[..., 113:193].clamp_(-1., 1.).mul_(live[..., None])
