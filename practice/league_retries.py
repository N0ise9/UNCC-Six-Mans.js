"""Causal one-step recovery examples for the large driver's button decisions."""
import torch
from torch.nn import functional as F

from league_imitation import known_controls, BASE_WIDTH, V3_WIDTH
from match_freedom import _parameters

RECENT = BASE_WIDTH + V3_WIDTH
LIMIT = 48


def omit_press(x, before, buttons):
    """Rebuild only the prior control, preserving the midpoint's older main tick."""
    slot = torch.arange(len(buttons), device=x.device)
    x[slot, buttons-12] = 0.
    main = x[:, 193] <= .5
    signed = x[slot, RECENT+5+buttons]
    x[slot, RECENT+5+buttons] = torch.where(main, -1., signed)
    duration = -((-before[:, RECENT+11]).relu()+2/15).clamp_max(1.)
    x[:, RECENT+11] = torch.where(main & (buttons == 0), duration, x[:, RECENT+11])


def _spread(eligible, limit):
    ids = eligible.nonzero().flatten()
    n = min(limit, len(ids))
    return ids[torch.arange(n, device=eligible.device)*len(ids)//max(n, 1)]


@torch.no_grad()
def collect(batch, seats):
    """Select held starts with matched released controls, before input augmentation.

    Both links must be known for this exact car. Omit only an initial press,
    never fabricate a second jump from a car already leaving the floor.
    Use no future observations as inputs and never carry a view of a whole replay.
    """
    if len(batch.x) <= seats or len(batch.x) % seats:
        return None
    current = batch.actions[seats:, 5:]
    prior = batch.play[seats:, -3:]
    earlier = batch.play[:-seats, -3:]
    x = batch.x[seats:]
    ground = x[:, 11] > .5
    usable = torch.stack((ground, x[:, 10] > 0, ground), 1)
    eligible = usable & (earlier == 0.) & (prior == batch.actions[:-seats, 5:])
    eligible &= (x[:, -12:-9] == prior) & (x[:, 13:14] < .5)
    eligible &= (x[:, 193:194] > .5) | (x[:, RECENT+5:RECENT+8] == 2.*prior-1.)
    positive = eligible & (prior == 1.) & (current == 1.)
    neutral = eligible & (prior == 0.) & (current == 0.)
    pieces = []
    for b in range(3):
        starts = _spread(positive[:, b], LIMIT)
        # Two examples of waiting for every retry. Ordinary replay losses
        # separately teach releases, ongoing holds, and first-time presses.
        negatives = _spread(neutral[:, b], len(starts)*2)
        n = min(len(starts), len(negatives)//2)
        if n:
            ids = torch.cat((starts[:n], negatives[:2*n]))
            pieces.append((ids, torch.full_like(ids, b), torch.arange(3*n, device=x.device) < n))
    if not pieces:
        return None
    ids, keys, target = [torch.cat(v) for v in zip(*pieces, strict=True)]
    inputs = x.index_select(0, ids)
    known_controls(inputs)
    retry = inputs[target]
    omit_press(retry, batch.x[ids[target]], keys[target])
    inputs[target] = retry
    return inputs, batch.history[ids+seats], keys, target


def loss(student, examples):
    x, past, keys, target = examples
    output, _ = student.model(x, past)
    logits = (_parameters(output, torch.tanh)[2]+student.bias).gather(1, keys[:, None]).squeeze(1)
    # Focus on decisive errors. Negative samples contribute even when the
    # current driver would already have made the missed start on its own.
    sign = target.to(logits.dtype)*2.-1.
    return F.softplus(-sign*logits).mean()
