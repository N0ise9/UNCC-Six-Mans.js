"""Reconstruct the online driver's compressed memory on replay main ticks."""
from functools import lru_cache

import torch

from league_memory import ALPHAS, MATCH_TICKS, features
from league_replay_features import _starts


@lru_cache(maxsize=8)
def _rates(device):
    scale = torch.tensor((*ALPHAS, 1./MATCH_TICKS), device=device, dtype=torch.float32)
    decay = 1.-scale
    decay[-1] = 1.
    return scale[:, None], decay[:, None]


def _boundaries(rows, reset, main):
    # The native reader excludes demolition placeholders and starts another
    # segment on respawn. Carry only the match mean through a normal goal or
    # kickoff. Unknown cuts and time reversals start fresh for every summary.
    now = rows[main, :7]
    previous = rows[(main-1).clamp_min(0), :7]
    goals = now[:, 4:6]-previous[:, 4:6]
    restart = ((now[:, 0] > previous[:, 0]) & (goals >= 0).all(1)
               & ((goals.sum(1) == 1) | (now[:, 6] > previous[:, 6])))
    cut = reset[main]
    return torch.stack((cut, cut, cut, cut & ~restart), 1)


def summaries(x, rows, reset, main, owner, scored, carry=None):
    """Return prior memory for each packet and the state at the scoring seam.

    A chunk can start on a refinement of the preceding chunk's last main
    decision. Preserve both the memory that decision saw and the unnormalized
    sum it produced. Prior context and future label overlap never count twice.
    """
    scale, decay = _rates(x.device)
    facts = features(x.index_select(0, main))
    samples = torch.cat((facts, torch.ones_like(facts[..., :1])), -1)
    totals = samples[:, :, None, :] * scale
    clear = _boundaries(rows, reset, main)
    if carry is not None:
        # Replace the entire prefix at its last main tick. index_copy_ keeps
        # the seam index on device, including at a chunk-ending midpoint.
        seam = owner[scored.start-1:scored.start]
        clear.index_fill_(0, seam, True)
        totals.index_copy_(0, seam, carry[1])

    # Inclusive segmented sums in O(log T) device passes. Each numerator and
    # its observation mass use the same decay. The fourth row never decays.
    age = (torch.arange(len(main), device=x.device)[:, None]-_starts(clear))[:, None, :, None]
    span = 1
    while span < len(main):
        totals[span:] = totals[span:] + totals[:-span]*(decay*(age[span:] >= span))
        decay = decay.square()
        span *= 2

    # Shift to *before* the current decision and share the result across its
    # refinements. No action label, including the current one, enters memory.
    last = owner[scored.stop-1:scored.stop]
    after = totals.index_select(0, last)
    totals[..., :31] /= totals[..., 31:]
    prior = torch.roll(totals, 1, 0)
    prior.masked_fill_(clear[:, None, :, None], 0.)
    if carry is not None:
        prior.index_copy_(0, seam, carry[0])
    return prior.index_select(0, owner), (prior.index_select(0, last), after)
