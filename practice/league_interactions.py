"""First-touch competition, car interactions and conditional 3D continuations."""

from collections import deque
from math import isfinite

import torch
from torch import nn
import torch.nn.functional as F

from league_interactions_cpu import CONSTANTS, LAYERS, evaluate
from league_world_data import HORIZONS

WARMUP = 64
WINDOW = 64


class InteractionNet(nn.Module):
    def __init__(self):
        super().__init__()
        for name, dims in LAYERS.items():
            self.add_module(name, nn.Linear(*dims))
        self.register_buffer("scale", torch.tensor(CONSTANTS), persistent=False)
        self.register_buffer("trust", torch.zeros(3))
        # Migrated drivers see exactly their existing trajectories at first.
        nn.init.zeros_(self.paths.weight)
        nn.init.zeros_(self.paths.bias)
        with torch.no_grad():
            self.events.bias.view(3, 21)[:, :6].fill_(-3.0)

    def _layer(self, name, value, activate=True):
        y = getattr(self, name)(value)
        return F.silu(y) if activate else y

    def forward(self, x, hidden, commands, motion, other, *, trace=None, updates=0):
        return evaluate(
            x,
            hidden,
            commands,
            motion,
            other,
            self.scale,
            self._layer,
            torch,
            self.trust,
            trace,
            updates,
        )


def _mean(error, mask):
    return error.masked_fill(~mask, 0.0).sum() / mask.sum().clamp_min(1)


def _targets(labels):
    hit = labels[..., 5]
    known = hit[:, 0].isfinite()
    valid = hit.nan_to_num()
    targets = torch.cat((1.0 - valid.sum(1, keepdim=True), valid), 1)
    return known, targets


def _group(p):
    # Compare to the existing 4-way first-contact head on the same outcomes.
    return torch.stack((p[:, 0], p[:, 1], p[:, 2:4].sum(1), p[:, 4:].sum(1)), -1)


def objective(result, labels, batch, prior, model=None):
    """Only the realized branch receives a conditional trajectory target.

    A short clip with an unknown one-second outcome may still teach the
    earlier heads. No ground truth is passed into a forecast.
    """
    scores, events, geometry, offsets = (
        result.scores,
        result.events,
        result.geometry,
        result.offsets,
    )
    known, targets = _targets(labels)
    first = _mean(-(scores.log_softmax(1) * targets).sum(1), known)
    flags = labels[..., :5]
    bce = F.binary_cross_entropy_with_logits(
        events[..., :5], flags.nan_to_num(), reduction="none"
    )
    behavior = _mean(bce, flags.isfinite())
    hit = labels[..., 5:6] == 1.0
    observed = torch.cat((labels[..., 21:24], labels[..., 9:21]), -1)
    valid = hit & observed.isfinite()
    pose = _mean(
        F.smooth_l1_loss(geometry, observed.nan_to_num(), beta=0.06, reduction="none"),
        valid,
    )
    velocity = labels[..., 6:9]

    def error(v):
        return F.smooth_l1_loss(v, velocity.nan_to_num(), beta=0.04, reduction="none")

    redirect = _mean(error(events[..., 6:9]), hit & velocity.isfinite())
    if model is not None:
        # Also train the same response function on actual collision geometry.
        # Only the predicted version above can influence branches or the driver.
        actual = model.redirect(F.silu(model.collision(observed.nan_to_num()))).tanh()
        redirect = redirect + 0.5 * _mean(
            error(actual), valid.all(-1, keepdim=True) & velocity.isfinite()
        )
    residual = (batch.motion[..., 7:10] - prior[..., 7:10]) * 6000.0
    scale = offsets.new_tensor((400.0, 1000.0, 2000.0))[None, :, None]
    measured = (targets[:, :, 1, None, None] * offsets).sum(1)

    def path(guess):
        return F.smooth_l1_loss(
            guess / scale, residual.nan_to_num() / scale, beta=0.15, reduction="none"
        ).mean(-1)

    ok = residual.isfinite().all(-1)
    individual = _mean(path(measured), known[:, 1:2] & ok)
    average = _mean(path(result.expected - result.reference), ok & known[:, 1:2])
    return (
        0.2 * first
        + 0.6 * behavior
        + 0.25 * pose
        + 0.35 * redirect
        + individual
        + 0.3 * average
    )


class Interactions:
    """Own the new optimizer, transfer boundaries and held-out comparisons."""

    def __init__(self, device, saved=None):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(79134)
            self.model = InteractionNet().to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=0.0006,
            weight_decay=0.0001,
            fused=torch.device(device).type == "cuda",
        )
        self.updates = self.samples = 0
        self.rows = deque(maxlen=WINDOW)
        self.choices = torch.linspace(0.0, 1.0, 5, device=device)
        self.regret = torch.zeros((5, 3), device=device)
        if saved is not None:
            if saved["version"] != 1:
                raise ValueError("Unknown interaction checkpoint")
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.updates, self.samples = saved["updates"], saved["samples"]
            self.regret.copy_(saved["regret"])
            self.rows.extend(saved["rows"])

    def state(self):
        return dict(
            version=1,
            updates=self.updates,
            samples=self.samples,
            rows=list(self.rows),
            model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),
            regret=self.regret,
        )

    @torch.no_grad()
    def _calibrate(self, result, residual):
        # Learn how much of the expected displacement to use at each horizon
        # from pre-update TRAINING errors only. Keep the old path as option
        # zero; a branch must save at least one game unit on average.
        delta = result.expected - result.reference
        valid = residual.isfinite().all(-1)
        miss = (self.choices[:, None, None, None] * delta - residual.nan_to_num()).norm(
            dim=-1
        )
        change = (miss - miss[:1]).masked_fill(~valid, 0.0).sum(1) / valid.sum(
            0
        ).clamp_min(1)
        self.regret.lerp_(change, 0.01 * valid.any(0).float())
        if self.updates >= WARMUP:
            best, choice = self.regret.min(0)
            target = torch.where(best < -1.0, self.choices[choice], 0.0)
            self.model.trust.lerp_(target, 0.03)

    def learn(self, batch, hidden, prior, other, labels):
        if labels is None:
            return prior
        valid = labels[:, 0, :, 5].isfinite()
        usable = int(valid.any(1).sum())
        if not usable:
            return prior
        self.optimizer.zero_grad(set_to_none=True)
        out, result = self.model(batch.x, hidden.detach(), batch.actions, prior, other)
        loss = objective(result, labels, batch, prior, self.model)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        residual = (batch.motion[..., 7:10] - prior[..., 7:10]) * 6000.0
        self._calibrate(result, residual.masked_fill(~valid[..., None], torch.nan))
        self.updates += 1
        self.samples += usable
        return out.detach()

    def supervision(self, batch, hidden, prior, other, labels, *, return_forecast=False):
        # Backpropagate only through the student's causal features. The
        # frozen estimator must explain measured events, not maximize its
        # own guessed success or promote an untested proposed play.
        frozen = {k: v.detach() for k, v in self.model.named_parameters()}
        forecast, result = torch.func.functional_call(
            self.model, frozen, (batch.x, hidden, batch.actions, prior.detach(), other)
        )
        loss = objective(result, labels, batch, prior.detach())
        return (loss, forecast.detach()) if return_forecast else loss

    @torch.no_grad()
    def observe(self, batch, labels, baseline, prior, output, result):
        # Use only unrehearsed replay examples here. Scripted situations
        # and intentionally duplicated alternative prefixes have separate tests.
        p, events = result.probabilities, result.events
        known, targets = _targets(labels)
        actual = _group(targets)
        hit = (targets[:, 0] == 0) & known
        velocity = (targets[:, 1:, :, None] * labels[..., 6:9].nan_to_num()).sum(1)
        # First hitter isn't known at decision time. Compare the conditional
        # mean over all possible hitters to the existing hit velocity estimate.
        odds = p[:, 1:]
        conditional = odds / odds.sum(1, keepdim=True).clamp_min(1.0e-9)
        outgoing = (conditional[..., None] * events[..., 6:9]).sum(1)
        totals = [known.sum(0), hit.sum(0)]
        for who, v, path in (
            (_group(p), outgoing, output),
            (baseline[..., :4].softmax(-1), baseline[..., 5:8], prior),
        ):
            first = (who - actual).square().sum(-1)
            miss = (v - velocity).norm(dim=-1) * 6000.0
            ball = (path[..., 7:10] - batch.motion[..., 7:10]).norm(dim=-1) * 6000.0
            totals.extend(
                (
                    first.masked_fill(~known, 0.0).sum(0),
                    miss.masked_fill(~hit, 0.0).sum(0),
                    ball.masked_fill(~known, 0.0).sum(0),
                )
            )
        flags = labels[..., :5]
        valid = flags.isfinite()
        brier = (events[..., :5].sigmoid() - flags.nan_to_num()).square()
        scores = torch.stack(
            (valid, flags.nan_to_num(), brier.masked_fill(~valid, 0.0)), -1
        )
        raw = (
            result.expected
            - result.reference
            + 6000.0 * (prior[..., 7:10] - batch.motion[..., 7:10])
        ).norm(dim=-1)
        rows = torch.cat(
            (
                torch.stack(totals, 1),
                scores.sum((0, 1)).flatten(1),
                raw.masked_fill(~known, 0.0).sum(0)[:, None],
            ),
            1,
        ).tolist()
        if not all(isfinite(v) for row in rows for v in row):
            raise FloatingPointError("Invalid interaction comparison")
        self.rows.append(rows)

    def report(self):
        scores = []
        for i, t in enumerate(HORIZONS):
            totals = [sum(row[i][k] for row in self.rows) for k in range(24)]
            n, hits, first, vel, ball, base, vel0, ball0 = totals[:8]
            behaviors = []
            for k in range(8, 23, 3):
                size, pos, error = totals[k : k + 3]
                rate = pos / size if size else None
                behaviors.append(
                    dict(
                        samples=int(size),
                        positive=int(pos),
                        brier=error / size if size else None,
                        base=rate * (1.0 - rate) if size else None,
                    )
                )
            scores.append(
                dict(
                    ms=round(t * 1000),
                    samples=int(n),
                    hits=int(hits),
                    first=first / n if n else None,
                    base=base / n if n else None,
                    velocity=vel / hits if hits else None,
                    velocityBase=vel0 / hits if hits else None,
                    ball=ball / n if n else None,
                    ballBase=ball0 / n if n else None,
                    ballRaw=totals[23] / n if n else None,
                    behaviors=behaviors,
                )
            )
        return dict(
            version=1,
            updates=self.updates,
            samples=self.samples,
            batches=len(self.rows),
            horizons=scores,
            trust=self.model.trust.tolist(),
        )
