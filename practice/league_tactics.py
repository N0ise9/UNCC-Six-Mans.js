"""Action-conditioned forecasts through four seconds. Never a control override."""
from collections import deque
from math import isfinite

import torch
from torch import nn
import torch.nn.functional as F

import league_ball_flight as flight
from league_branches import COPIES
from league_large_cpu import WIDTH
from match_policy import BASE_WIDTH

DEADLINES = (1000, 2000, 3000, 4000)
WARMUP = 64
WINDOW = 64
COUNTS = ("updates", "replaySamples", "simulationSamples", "transfers", "goals")


class TacticalModel(nn.Module):
    """Refine the short forecast and extend its last position at 3 and 4 s."""
    def __init__(self):
        super().__init__()
        self.scene = nn.Linear(32+WIDTH+96+51+95, 192)
        self.states = nn.Linear(192, len(DEADLINES)*96)
        self.read = nn.Linear(96, 31)
        # Start from the established paths. Especially in midfield, scoring
        # in one second is rare. Do not begin with a 2/3 goal probability.
        with torch.no_grad():
            self.read.weight[:6].zero_()
            self.read.bias[:6].zero_()
            self.read.bias[6:8] = -1.6
            self.read.bias[19:22] = torch.tensor((0., -5., -5.))

    def forward(self, x, hidden, commands, motion, logits):
        tokens = x[:, BASE_WIDTH+38:BASE_WIDTH+133]
        inputs = torch.cat((x[:, :32], hidden, commands.nan_to_num().flatten(1),
                            commands.isfinite().float().flatten(1), motion.flatten(1),
                            logits.softmax(-1).flatten(1), tokens), 1)
        scene = F.silu(self.scene(inputs))
        states = F.silu(self.states(scene)).reshape(-1, len(DEADLINES), 96)
        raw = self.read(states)
        allies = (tokens[:, :38].reshape(-1, 2, 19)[..., 18] > .5).any(1)
        raw[..., 10].masked_fill_(~allies[:, None], -20.)
        raw[..., 14].masked_fill_(~allies[:, None], -20.)
        return scene, states, raw


def anchor(motion):
    initial = torch.cat((motion[:, 1:, :3], motion[:, 1:, 7:10]), -1)
    return torch.cat((initial, initial[:, 1:].expand(-1, 2, -1)), 1)


def probabilities(raw):
    first = raw[..., 8:12].softmax(-1)
    second = raw[..., 12:16].softmax(-1)[..., 1:]*(1.-first[..., :1])
    # No second event unless there was a first one by the same deadline.
    second = torch.cat((1.-second.sum(-1, keepdim=True), second), -1)
    # Conditional on a scoreless game since this origin, forecast the next
    # second. Integrate once, so the same score cannot recur at each horizon.
    hazard = raw[..., 19:22].softmax(-1)
    none = hazard[..., :1].cumprod(1)
    start = torch.cat((torch.ones_like(none[:, :1]), none[:, :-1]), 1)
    goals = torch.cat((none, (hazard[..., 1:]*start).cumsum(1)), -1)
    reactions = raw[..., 22:].reshape(*raw.shape[:2], 3, 3).softmax(-1)
    return first, second, raw[..., 16:19].softmax(-1), goals, reactions


def _mean(values, mask):
    return values.masked_fill(~mask, 0.).sum()/mask.sum().clamp_min(1)


def _category(logits, target):
    cost = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.nan_to_num().long().flatten(),
                           reduction="none")
    return _mean(cost, target.isfinite().flatten())


def objective(raw, motion, labels, *, grouped=False):
    valid = labels[..., :6].isfinite()
    target = labels[..., :6].nan_to_num()
    prediction = anchor(motion)+raw[..., :6]
    distance = F.smooth_l1_loss(prediction, target, beta=.05, reduction="none")
    path = _mean(distance, valid)
    if grouped:
        # Learn the difference made by a control sequence from identical
        # starts. A truncated copy must not pull the others toward a reset.
        def centered(v):
            g = v.reshape(-1, COPIES, *v.shape[1:])
            return (g-g.mean(1, keepdim=True)).reshape_as(v)
        all_valid = valid.view(-1, COPIES, *valid.shape[1:]).all(1).repeat_interleave(COPIES, 0)
        change = F.smooth_l1_loss(centered(prediction), centered(target), beta=.03, reduction="none")
        path = path+_mean(change, all_valid)
    # Estimate expected Euclidean error. Stop the uncertainty target from
    # incentivizing larger or smaller residuals in the path itself.
    error = (prediction.detach()-target).reshape(*target.shape[:2], 2, 3).norm(dim=-1)
    uncertainty = _mean((F.softplus(raw[..., 6:8])-error).square(),
                        valid.reshape(*valid.shape[:2], 2, 3).all(-1))
    first = _category(raw[..., 8:12], labels[..., 6])
    second = _category(raw[..., 12:16], labels[..., 7].masked_fill(~(labels[..., 6] > 0), torch.nan))
    possession = _category(raw[..., 16:19], labels[..., 8])
    outcome = labels[..., 9]
    previous = torch.cat((torch.zeros_like(outcome[:, :1]), outcome[:, :-1]), 1)
    goal = _category(raw[..., 19:22], outcome.masked_fill(previous != 0, torch.nan))
    opponents = _category(raw[..., 22:].reshape(*labels.shape[:2], 3, 3), labels[..., 10:])
    return path+.1*uncertainty+.10*(first+second+possession+opponents)+.2*goal


class Tests:
    """Only unseen replays and independent frozen-start simulations enter here."""
    def __init__(self, rows=()):
        if len(rows) > WINDOW or any(len(row) != len(DEADLINES) or
                any(len(v) != 16 or not all(map(isfinite, v)) for v in row) for row in rows):
            raise ValueError("Invalid tactical validation window")
        self.rows = deque(rows, maxlen=WINDOW)

    @torch.no_grad()
    def observe(self, raw, x, motion, labels, scale):
        baseline = anchor(motion)
        car = x[:, None, :3]*scale[0]
        ball = car+x[:, None, 15:18]*scale[1]
        valid = labels[..., :6].isfinite().all(-1)
        totals = [valid.sum(0), (labels[..., 9] > 0).sum(0)]
        for guess in (baseline+raw[..., :6], baseline):
            for start, origin, unit in ((3, ball, 6000.), (0, car, 2300.)):
                point = origin+guess[..., start:start+3]*unit
                point = flight._bounds(point, start == 3, torch)
                truth = origin+labels[..., start:start+3]*unit
                totals.append((point-truth).norm(dim=-1).masked_fill(~valid, 0.).sum(0))
        for i, probs in enumerate(probabilities(raw)):
            target = labels[..., 6+i] if i < 4 else labels[..., 10:]
            known = target.isfinite()
            actual = F.one_hot(target.nan_to_num().long(), probs.shape[-1])
            error = (probs-actual).square().sum(-1).masked_fill(~known, 0.)
            dims = (0, 2) if i == 4 else (0,)
            totals.extend((error.sum(dims), known.sum(dims)))
        row = torch.stack(totals, 1).tolist()
        if any(not all(map(isfinite, v)) for v in row):
            raise FloatingPointError("Invalid held-out tactical prediction")
        self.rows.append(row)

    def report(self):
        horizons = []
        for i, ms in enumerate(DEADLINES):
            v = [sum(col) for col in zip(*(row[i] for row in self.rows), strict=True)] if self.rows else [0]*16
            n = int(v[0])
            stats = dict(ms=ms, samples=n, goals=int(v[1]))
            for j, key in enumerate(("ball", "car", "ballBase", "carBase")):
                stats[key] = v[2+j]/n if n else None
            for j, key in enumerate(("first", "second", "possession", "goal", "opponent")):
                error, count = v[6+2*j:8+2*j]
                stats[key] = error/count if count else None
            horizons.append(stats)
        return dict(batches=len(self.rows), horizons=horizons)


class Tactics:
    def __init__(self, device, saved=None):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(457828)
            self.model = TacticalModel().to(device)
        self.scale = torch.as_tensor(flight.SCALE, device=device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.0005, weight_decay=.0001,
                                           fused=torch.device(device).type == "cuda")
        self.counts = dict.fromkeys(COUNTS, 0)
        if saved is not None:
            if (saved.get("version") != 1 or set(saved["counts"]) != set(COUNTS)
                    or any(type(k) is not int or k < 0 for k in saved["counts"].values())):
                raise ValueError("Invalid tactical state")
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.counts.update(saved["counts"])
        self.validation = Tests(saved["validation"] if saved else ())
        self.simulation = Tests(saved["simulation"] if saved else ())

    @property
    def updates(self):
        return self.counts["updates"]

    def state(self):
        return dict(version=1, counts=self.counts.copy(), model=self.model.state_dict(),
                    optimizer=self.optimizer.state_dict(), validation=list(self.validation.rows),
                    simulation=list(self.simulation.rows))

    def report(self):
        return dict(version=1, **self.counts, validation=self.validation.report(),
                    simulation=self.simulation.report())

    def learn(self, batch, hidden, output, labels, *, simulation, grouped):
        if labels is None:
            return
        usable = labels.isfinite().any((1, 2))
        count, goals = torch.stack((usable.sum(), (labels[..., 9] > 0).any(1).sum())).tolist()
        if not count:
            return
        motion, logits = (v.detach() for v in output)
        self.optimizer.zero_grad(set_to_none=True)
        raw = self.model(batch.x, hidden.detach(), batch.actions, motion, logits)[2]
        loss = objective(raw, motion, labels, grouped=grouped)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.counts["updates"] += 1
        self.counts["simulationSamples" if simulation else "replaySamples"] += count
        self.counts["goals"] += goals

    @torch.no_grad()
    def validate(self, batch, hidden, output, labels, *, simulation):
        if labels is None or not self.updates:
            return
        raw = self.model(batch.x, hidden, batch.actions, *output)[2]
        tests = self.simulation if simulation else self.validation
        tests.observe(raw, batch.x, output[0], labels, self.scale)

    def supervision(self, batch, hidden, output, labels):
        # The only path to the driver is through its existing causal embedding.
        frozen = {k: p.detach() for k, p in self.model.named_parameters()}
        motion, logits = (v.detach() for v in output)
        raw = torch.func.functional_call(self.model, frozen, (batch.x, hidden, batch.actions, motion, logits))[2]
        self.counts["transfers"] += 1
        return objective(raw, motion, labels)
