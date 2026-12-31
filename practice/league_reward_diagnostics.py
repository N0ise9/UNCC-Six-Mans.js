"""Rolling, per-seat reward accounting for regulation self-play only."""
import numpy as np
import torch

from league_rewards import KEYS

WINDOWS = 192


def buffer(like):
    return like.new_zeros((4, len(KEYS)+1))


def tally(out, credits, active, blocked):
    """Captured in the simulation graph. No per-decision host reads."""
    values = credits.view(-1, len(KEYS))*active.reshape(-1, 1)
    pos, neg = values > 0., values < 0.
    mixed = pos[:, 1:].any(-1) & neg[:, 1:].any(-1)
    out[:, :-1].add_(torch.stack((values.relu(), (-values).relu(), pos, neg)).sum(1))
    out[0, -1].add_(active.sum())
    out[1, -1].add_(mixed.sum())
    out[2, -1].add_((blocked & active).sum())


def record(history, mode, update, sample):
    history.append((update, mode, sample))
    del history[:-WINDOWS]
    return report(history)


def report(history):
    by_mode = dict.fromkeys(("1", "2", "3"), 0)
    totals = np.zeros((4, len(KEYS)+1))
    for _, mode, sample in history:
        by_mode[str(mode)] += int(sample[0][-1])
        totals += sample
    rewards = {}
    for key, (earned, cost, positive, negative) in zip(KEYS, totals[:, :-1].T.tolist(), strict=True):
        rewards[key] = dict(earned=round(earned, 6), cost=round(cost, 6),
                            positive=int(positive), negative=int(negative))
    return dict(version=1, since=history[0][0] if history else 0, windows=len(history),
                decisions=sum(by_mode.values()), byMode=by_mode, totals=rewards,
                conflicts=int(totals[1, -1]), blocked=int(totals[2, -1]))
