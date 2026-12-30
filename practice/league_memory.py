"""Per-driver tactical history shared by training, evaluations and LAN.

The first 32 rows keep their original order and scale. Four additional rows
summarize *completed* main decisions. Midpoints only read these rows.
"""
from functools import lru_cache

import numpy as np

from match_policy import BASE_WIDTH

SHORT = 32
TIMES = (2, 8, 25)
ALPHAS = tuple(1. / (seconds * 15) for seconds in TIMES)
MATCH_TICKS = 4500
SHAPE = (SHORT + 4, 32)


def features(x):
    """31 bounded signals from one or many ordinary driver observations.

    Arrival order changes during play. Group the cars by side before
    accumulating so a new first man never inherits another player's traits.
    Pressure and possible control are geometric cues, not possession labels.
    """
    if isinstance(x, np.ndarray):
        cat = lambda values: np.concatenate(values, axis=-1)
    else:
        import torch
        cat = lambda values: torch.cat(values, dim=-1)
    field = x[..., BASE_WIDTH:]
    me = field[..., 19:38]
    others = field[..., 38:133].reshape(*x.shape[:-1], 5, 19)
    ball = field[..., 9:12]
    velocity = field[..., 12:15]
    offset = others[..., :3] - ball[..., None, :]
    relative = others[..., 3:6]*(2300./6000.) - velocity[..., None, :]
    gap = (offset*offset).sum(-1, keepdims=True)
    close = gap < (290./5200.)**2
    matched = (relative*relative).sum(-1, keepdims=True) < (750./6000.)**2
    live = (others[..., 18:19] > .5) & (others[..., 17:18] < .5)
    speed = (others[..., 3:6]**2).sum(-1, keepdims=True)**.5
    teams = cat((live, others[..., 1:2]+me[..., None, 1:2], others[..., 4:5],
                 speed, others[..., 15:16], 1.-others[..., 16:17],
                 gap < (900./5200.)**2, close & matched))*live
    # Fractions of the two teammate and three opponent slots. Absences
    # contribute zero. Scale all positions in the same team-relative frame.
    return cat((me[..., :6], me[..., 15:17], me[..., :3]+ball, velocity, field[..., 8:9],
                teams[..., :2, :].sum(-2)*.5, teams[..., 2:, :].sum(-2)*(1./3.))).clip(-1., 1.)


@lru_cache(maxsize=8)
def _rates(device):
    if device is None:
        return np.asarray(ALPHAS, dtype=np.float32)
    import torch
    return torch.tensor(ALPHAS, device=device, dtype=torch.float32)


def update_memory(old, facts):
    """Normalized exponential means plus an observation-weighted match mean."""
    if isinstance(old, np.ndarray):
        rates, result = _rates(None), np.empty_like(old)
    else:
        import torch
        rates, result = _rates(old.device), torch.empty_like(old)
    mass = old[..., :3, 31]*(1.-rates)+rates
    result[..., :3, 31] = mass
    prior = old[..., :3, :31]
    result[..., :3, :31] = prior+(facts[..., None, :]-prior)*(rates/mass)[..., None]
    n = old[..., 3, 31]*MATCH_TICKS+1.
    result[..., 3, 31] = n/MATCH_TICKS
    prior = old[..., 3, :31]
    result[..., 3, :31] = prior+(facts-prior)/n[..., None]
    return result


def advance(history, x, clear, *, done=None, active=None):
    """Advance all simulated seats. A goal clears the play, full time clears all."""
    import torch
    from league_design import motion
    length = SHORT if history.shape[1:] == SHAPE else history.shape[1]
    prior = torch.cat((history[:, 1:length], motion(x)[:, None]), 1)
    prior.masked_fill_(clear[:, None, None], 0.)
    if history.shape[1:] != SHAPE:
        return prior
    old = history[:, SHORT:]
    memory = update_memory(old, features(x))
    memory[:, :3].masked_fill_(clear[:, None, None], 0.)
    if active is not None:
        memory[:, 3] = torch.where(active[:, None], memory[:, 3], old[:, 3])
    memory[:, 3].masked_fill_((clear if done is None else done)[:, None], 0.)
    return torch.cat((prior, memory), 1)
