"""First impact from the moment of decision, including the control prefix."""
from collections import deque
from math import isfinite

import torch
from torch import nn
import torch.nn.functional as F

from league_branches import COPIES
from league_world_data import HORIZONS


class Impact(nn.Module):
    """Condition trajectory corrections on predicted contact, never true labels."""
    def __init__(self):
        super().__init__()
        self.event = nn.Sequential(nn.Linear(192+128+21, 96), nn.SiLU(), nn.Linear(96, 8))
        self.path = nn.Sequential(nn.Linear(192+8, 64), nn.SiLU(), nn.Linear(64, 6))
        # Old forecasts and saved planners start exactly where they left off.
        nn.init.zeros_(self.path[2].weight)
        nn.init.zeros_(self.path[2].bias)

    def forward(self, x, states, action, trace):
        features = torch.cat((x[:, :21], action), 1)
        event = self.event[1](self.event[0](torch.cat((states, features[:, None].expand(-1, 3, -1)), 2)))
        raw = self.event[2](event)
        # First toucher, elapsed fraction of this horizon and outgoing velocity.
        probability = raw[..., :4].softmax(-1)
        result = torch.cat((raw[..., 4:5].sigmoid(), raw[..., 5:].tanh()), -1)
        h = self.path[1](self.path[0](torch.cat((states, probability, result), 2)))
        correction = self.path[2](h).tanh()*(1.-probability[..., :1])
        if trace is not None:
            trace.update(event=event, contact=torch.cat((raw[..., :4], result), -1),
                         redirect=h, correction=correction)
        return correction


def loss(predicted, motion, target, labels, grouped):
    """Preserve ordinary flight accuracy while emphasizing real hits and redirects."""
    who = labels[..., 0].long()
    hit = who > 0
    classification = F.cross_entropy(predicted[..., :4].flatten(0, 1), who.flatten(),
                                     reduction="sum", ignore_index=-1)/(who >= 0).sum().clamp_min(1)
    def error(a, b):
        return F.smooth_l1_loss(a, b.nan_to_num(), beta=.04, reduction="none").mean(-1)
    # A confirmed no-hit is useful for classification only.
    measured = error(predicted[..., 4:], labels[..., 1:])
    ball = motion[..., 7:13]
    actual = target[..., 7:13]
    post = error(ball, actual)
    masked = (measured+post).masked_fill(~hit, 0.).sum()/hit.sum().clamp_min(1)
    result = .045*classification+.18*masked
    if grouped:
        # Subtract each pair rather than the group mean. A goal in another
        # copy doesn't invalidate an intact pair. Include hits vs misses.
        i, j = torch.triu_indices(COPIES, COPIES, 1, device=target.device)
        def paired(t):
            v = t.unflatten(0, (-1, COPIES))
            return v[:, i], v[:, j]
        a, b = paired(ball)
        y, z = paired(actual)
        first, second = paired(who)
        valid = (first >= 0) & (second >= 0) & ((first > 0) | (second > 0))
        # Focus the extra signal on trajectories with a measurable change.
        valid &= (y-z).norm(dim=-1) >= .015
        delta = error(a-b, y-z)
        result = result+.25*delta.masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(1)
    return result


class Tests:
    """Separate held-out replay and matched-physics errors at each horizon."""
    def __init__(self, saved=None):
        if saved is not None and saved["version"] != 1:
            raise ValueError("Incompatible impact scores")
        self.data = {k: deque((saved or {}).get(k, []), maxlen=64) for k in ("replay", "matched")}

    def state(self):
        return dict(version=1, **{k: list(v) for k, v in self.data.items()})

    @torch.no_grad()
    def observe(self, batch, labels, outputs, events, *, matched=False):
        who = labels[..., 0].long()
        known, hit = who >= 0, who > 0
        truth = F.one_hot(who.clamp_min(0), 4)
        rows = [known.sum(0), hit.sum(0)]
        for (motion, _), raw in zip(outputs, events, strict=True):
            brier = (raw[..., :4].softmax(-1)-truth).square().sum(-1)
            dt = (labels[..., 1]-raw[..., 4]).abs()*motion.new_tensor(HORIZONS)*1000.
            speed = (labels[..., 2:]-raw[..., 5:]).norm(dim=-1)*6000.
            position = (batch.motion[..., 7:10]-motion[..., 7:10]).norm(dim=-1)*6000.
            rows.append(brier.masked_fill(~known, 0.).sum(0))
            rows.extend(value.masked_fill(~hit, 0.).sum(0) for value in (dt, speed, position))
        record = torch.stack(rows, 1).tolist()
        if not all(isfinite(v) for row in record for v in row):
            raise FloatingPointError("Invalid contact predictions")
        self.data["matched" if matched else "replay"].append(record)

    def report(self):
        result = {}
        for key, records in self.data.items():
            result[key] = []
            if not records:
                continue
            for i, sec in enumerate(HORIZONS):
                n, hits, *sums = [sum(column) for column in zip(*(r[i] for r in records), strict=True)]
                row = dict(ms=round(1000*sec), samples=int(n), hits=int(hits))
                for j, name in enumerate(("touch", "timing", "velocity", "path")):
                    count = hits if j else n
                    for offset, suffix in ((0, ""), (4, "Base")):
                        row[name+suffix] = sums[j+offset]/count if count else None
                result[key].append(row)
        return result
