"""Learn how much to trust each ball path without re-fitting either reference."""
from collections import deque
from math import isfinite

import torch
from torch import nn

import league_ball_flight as flight
from league_branches import COPIES
from league_world_data import HORIZONS


CATEGORIES = ("flight", "rebound", "self", "ally", "rival", "unknown")


class Blender:
    def __init__(self, device, saved=None):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17298)
            self.model = nn.Sequential(nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 3)).to(device)
            nn.init.zeros_(self.model[-1].weight)
            nn.init.zeros_(self.model[-1].bias)
        self.constants = tuple(torch.as_tensor(v, device=device)
                               for v in (flight.TIMES, flight.DEADLINES, flight.SCALE))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001, weight_decay=.0001,
                                            fused=torch.device(device).type == "cuda")
        self.updates = 0
        self.tests = deque(maxlen=64)
        if saved is not None:
            if (saved.get("version") != 1 or type(saved["updates"]) is not int
                    or saved["updates"] < 0 or len(saved["tests"]) > self.tests.maxlen):
                raise ValueError("Invalid ball forecast checkpoint")
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.updates = saved["updates"]
            self.tests.extend(saved["tests"])

    def state(self):
        return dict(version=1, updates=self.updates, model=self.model.state_dict(),
                    optimizer=self.optimizer.state_dict(), tests=list(self.tests))

    def project(self, x, output):
        return flight.projected(x, output[0], self.constants[2], torch), output[1]

    def combine(self, x, action, base, contact, other, *, trace=None, train=False):
        # Reference errors train only the small weighting network. Driver
        # supervision can still differentiate through its own action path.
        with torch.no_grad():
            data, prior, physical = flight.inputs(x, action, base, contact[..., :4].softmax(-1),
                                                   contact, other, self.constants, torch)
        with torch.set_grad_enabled(train):
            logits = self.model(data)
        return flight.combine(action, base.detach(), physical, prior, logits, torch, trace)

    def learn(self, predicted, target, grouped):
        # Use the same distance as validation, normalized by time so the
        # two-second forecast doesn't drown out early touches and bounces.
        valid = target[..., 7:13].isfinite().all(-1)
        residual = predicted[..., 7:13]-target[..., 7:13].nan_to_num()
        seconds = self.constants[0][:, self.constants[1]]
        def error(value):
            return value[..., :3].norm(dim=-1)/seconds+.2*value[..., 3:].norm(dim=-1)
        loss = error(residual).masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(1)
        if grouped:
            # Keep the changes between same-start outcomes informative.
            # Shrinking every path toward one average can hide a useful hit.
            ok = valid.unflatten(0, (-1, COPIES)).all(1, keepdim=True)
            r = residual.unflatten(0, (-1, COPIES))
            respect = error(r-r.mean(1, keepdim=True)).masked_fill(~ok, 0.)
            loss = loss+.25*respect.sum()/(COPIES*ok.sum()).clamp_min(1)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1

    @torch.no_grad()
    def observe(self, batch, impact, rebound, blended, action, base):
        """Classify only after predicting, using the first event since t=0."""
        who = impact[..., 0]
        valid = batch.motion[..., 7:10].isfinite().all(-1)
        masks = torch.stack(((who == 0) & ~rebound, (who == 0) & rebound, who == 1,
                             who == 2, who == 3, who < 0), -1) & valid[..., None]
        errors = torch.stack([(v[..., 7:10]-batch.motion[..., 7:10]).norm(dim=-1)*6000.
                              for v in (blended, action, base)], -1)
        sums = errors[:, :, None].masked_fill(~masks[..., None], 0.).sum(0)
        values = torch.cat((masks.sum(0)[..., None], sums), -1).flatten().tolist()
        if not all(map(isfinite, values)):
            raise FloatingPointError("Invalid held-out ball path")
        self.tests.append(values)

    def report(self):
        totals = iter(map(sum, zip(*self.tests, strict=True)))
        rows = []
        for t in HORIZONS:
            row = dict(ms=round(t*1000))
            for key in CATEGORIES:
                n, mixed, action, base = (next(totals, 0.) for _ in range(4))
                row[key] = dict(samples=int(n), ball=mixed/n if n else None,
                                action=action/n if n else None, base=base/n if n else None)
            rows.append(row)
        return dict(version=1, updates=self.updates, batches=len(self.tests), horizons=rows)
