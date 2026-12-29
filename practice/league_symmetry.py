"""Open-play actor consistency under reflection across the pitch center line.

Reflect world X without changing teams, time, or player identity. These rows
are for an auxiliary loss only. They never replace a command or enter PPO as
if a reflected match had been played.
"""
from functools import lru_cache

import torch

from gpu_observations import PADS, _FIELD, _POSITION
from match_freedom import INPUTS, PRESSES, _parameters
from match_plans import PLAN_WIDTH
from match_policy import BASE_WIDTH, WIDTH
from match_rotation import SIGNALS
from neural_features import V3_WIDTH, V4_WIDTH
from neural_field import TIMES
from neural_memory import BINS, EVENTS


@lru_cache(maxsize=8)
def _reflection(device, dtype):
    """One signed permutation per device. No simulation or inference here."""
    index = list(range(INPUTS))
    signs = [1.] * INPUTS

    def invert(start, offsets, count=1, stride=0):
        for i in range(count):
            for offset in offsets:
                signs[start + stride*i + offset] = -1.

    # Car, ball and intercept, other cars, and nearest pads.
    invert(0, (0, 3, 6, 9, 15, 18, 22))
    invert(32, (1, 4, 7), 5, 13)
    invert(97, (1,), 4, 4)
    # Velocity change, spin change, local right, player cues, midpoint dv.
    # Spin and angular velocity are axial vectors, so Y and Z change sign.
    invert(0, (113, 117, 118, 120, 123, 194))
    invert(125, (0, 4), 5, 10)
    base = BASE_WIDTH
    invert(base, (9, 12, 16, 17))
    invert(base+19, (0, 3, 6, 9, 13, 14), 6, 19)
    invert(base+133, (0,), 2, 4)
    invert(base+141, (0, 1, 2, 3, 4, 5, 11, 12, 14, 16, 20, 21))
    invert(base, (192, 195))
    # Previous command, short-term displacement, and play history.
    invert(base+V3_WIDTH, (1, 3, 4, 13, 16, 19))
    invert(base+V4_WIDTH, (1, 4, 6), BINS, EVENTS)
    invert(base+_POSITION, (9, 10, 15, 16, 21, 22, 27, 28))

    # Field pads have fixed canonical coordinates in both views. Exchange
    # cooldowns with their physical mirror, even when the driver is orange.
    pads = sorted(PADS, key=lambda p: (p[1], p[0]))
    begin = base+_FIELD+1
    for i, (x, y) in enumerate(pads):
        index[begin+4*i+3] = begin+4*pads.index((-x, y))+3
    path = begin + 4*len(pads)
    invert(path, (1, 4), len(TIMES), 7)
    hits = path + 7*len(TIMES)
    invert(hits, (3,), 6, 8)
    invert(hits, (52,))
    cones = hits+54
    invert(cones, (0,), 3, 3)
    # Predicted touch outcomes are ordered center, negative and positive yaw.
    index[cones+3:cones+9] = index[cones+6:cones+9] + index[cones+3:cones+6]
    invert(WIDTH-12, (1, 2), 2, 6)
    invert(WIDTH, (13,))
    invert(WIDTH+SIGNALS, (3,), 4, 6)
    invert(WIDTH+SIGNALS+PLAN_WIDTH, (1,), 2, 6)
    invert(INPUTS-17, (1, 3, 4))
    return (torch.tensor(index, device=device), torch.tensor(signs, device=device, dtype=dtype),
            torch.tensor([1., -1., 1., -1., -1.], device=device, dtype=dtype),
            torch.as_tensor(PRESSES, device=device, dtype=dtype))


def reflect(x):
    """Mirror a direct observation, including its previous controls."""
    if x.shape[-1] != INPUTS:
        raise ValueError("Expected league driver observations")
    order, sign, _, _ = _reflection(x.device, x.dtype)
    return x.index_select(-1, order) * sign


def symmetry_loss(model, x):
    """Compare the two policy means and button probabilities, not samples.

    Learn both ways without choosing either behavior as ground truth. The
    main optimizer still grades actual outcomes. Leave the value estimate
    and exploration scales entirely to that optimizer.
    """
    if x.ndim != 2 or x.shape[-1] != INPUTS:
        raise ValueError("Expected a batch of league driver observations")
    x = x.detach()
    _, _, axes, bias = _reflection(x.device, x.dtype)
    output = model(torch.cat((x, reflect(x))))
    mean, _, logits = _parameters(output, torch.tanh)
    actual, mirrored = mean.chunk(2)
    p, q = (logits+bias).sigmoid().chunk(2)
    errors = (actual - mirrored*axes).square()
    ground = x[:, 11]
    # Steering controls the ground turn. Air rotation uses yaw, pitch and
    # roll. Keep some weight on these for a jump beginning on this tick.
    motion = (ground*errors[:, 1] + (1.-.9*ground)*errors[:, 2:].mean(-1)
              + .25*errors[:, 0] + .25*(p-q).square().sum(-1))
    # Left goes at a tied kickoff. Do not teach its opposite.
    valid = (x[:, 13] < .5) & (x[:, BASE_WIDTH+36] < .5)
    return (motion*valid).sum() / valid.sum().clamp_min(1)
