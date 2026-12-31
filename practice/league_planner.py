"""Learn proposals and measured consequences outside the driving graph."""
from collections import Counter, deque
from math import isfinite

import torch
from torch import nn
import torch.nn.functional as F

from league_design_cpu import ENTITIES, PRESENT, DEMO
from league_planner_cpu import (ERROR_SCALE, FIELD, GAIN_SCALE, GEOMETRY, GOALS, LAYERS,
                                MODES, OFFSET, OLD_WIDTH, POSITIONS, counts, ready)
import league_world_cars as players
from league_branches import COPIES, TACTICAL
from league_world_data import HORIZONS


class Advisor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cars = players.Cars()
        for key, (a, b, c) in LAYERS.items():
            self.add_module(key, nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c)))
        self.register_buffer("scales", torch.tensor(ERROR_SCALE), persistent=False)
        self.register_buffer("present", torch.tensor(ENTITIES[1:, PRESENT]), persistent=False)
        self.register_buffer("demo", torch.tensor(ENTITIES[1:, DEMO]), persistent=False)
        for name, value in (("positions", POSITIONS), ("goals", GOALS), ("field", FIELD), ("offset", OFFSET)):
            self.register_buffer(name, torch.tensor(value), persistent=False)

    def predictions(self, x, hidden):
        output = self.generate(torch.cat((x[:, :32], hidden), 1))
        return output.view(-1, MODES, 6, 8)

    def commands(self, x, hidden):
        raw = self.predictions(x, hidden)
        return torch.cat((raw[..., :5].tanh(), raw[..., 5:] >= 0.), -1)

    def imitation(self, x, hidden, target, importance=None):
        # Best-of-three supervision lets a different mode specialize on
        # each demonstration. Ignore unknown reconstructed replay inputs.
        raw = self.predictions(x, hidden)
        known = target.isfinite()
        y = target.nan_to_num()[:, None].expand_as(raw)
        axis = (raw[..., :5].tanh()-y[..., :5]).square()
        button = F.binary_cross_entropy_with_logits(raw[..., 5:], y[..., 5:], reduction="none")
        cost = torch.cat((axis, button), -1).masked_fill(~known[:, None], 0.).sum((-1, -2))
        costs = cost/known.sum((1, 2)).clamp_min(1)[:, None]
        loss = .97*costs.min(1).values+.03*costs.mean(1)
        weight = known.any((1, 2)).float()
        if importance is not None:
            weight *= importance
        return (loss*weight).sum()/weight.sum().clamp_min(1.)

    def estimates(self, x, hidden, commands, predicted):
        motion, logits = predicted
        effect = torch.cat((commands.nan_to_num().flatten(1), motion.flatten(1),
                            logits.softmax(-1).flatten(1)), 1)
        z = self.errors(torch.cat((x[:, :32], hidden, effect), 1))
        return F.softplus(z.view(-1, 3, 2))*self.scales, effect

    def geometry(self, x, motion, delta, valid):
        # Displacement alone cannot distinguish a stationary goalie from a
        # stationary car on the far side of the field. Include starting
        # offsets and forecast proximity to the ball for all cars and goals.
        relative = x[:, self.positions]*valid[..., None]
        others = 5200.*relative[:, :, None]+delta
        goals = self.goals[None, :, None]-x[:, None, None, :3]*self.field
        proximity = torch.cat((others, 2300.*motion[:, None, :, :3],
                               goals.expand(-1, -1, 3, -1)), 1)
        ball = x[:, None, None, 15:18]*self.offset+6000.*motion[:, None, :, 7:10]
        near = 1000./(1000.+(proximity-ball).norm(dim=-1))
        gaps = torch.cat((near[:, :5]*valid[..., None], near[:, 5:]), 1)
        return torch.cat((relative.flatten(1), gaps.flatten(1)), 1)

    def features(self, x, hidden, driver, commands, predicted, *, other=None):
        errors, effect = self.estimates(x, hidden, commands, predicted)
        delta, other_error = self.cars(x, hidden, commands)[:2] if other is None else other
        valid = (x[:, self.present] > .5) & (x[:, self.demo] < .5)
        others = torch.cat((delta.flatten(2)/2300., other_error/2300., valid[..., None]), -1)
        inputs = torch.cat((x[:, :32], driver, effect, (errors/self.scales).flatten(1),
                            (others*valid[..., None]).flatten(1),
                            self.geometry(x, predicted[0], delta, valid)), 1)
        return inputs, errors, delta, other_error

    def forecast(self, x, hidden, driver, commands, predicted, *, other=None):
        inputs, *paths = self.features(x, hidden, driver, commands, predicted, other=other)
        value = self.quality(inputs)
        gain = GAIN_SCALE*value[:, 0]
        sigma = GAIN_SCALE*(.5*value[:, 1].clamp(-10., 10.)).exp()
        return gain, sigma, *paths


def distances(motion, target):
    error = motion-target
    return torch.stack((6000.*error[..., 7:10].norm(dim=-1),
                        2300.*error[..., :3].norm(dim=-1)), -1)


def _restore(model, optimizer, saved):
    """Extend only the old scorer input and corresponding Adam moments."""
    weights, state = saved["model"], saved["optimizer"]
    name = "quality.0.weight"
    if weights[name].shape == (LAYERS["quality"][1], OLD_WIDTH):
        weights = {**weights, name: F.pad(weights[name], (0, GEOMETRY))}
        group, = state["param_groups"]
        index = group["params"][list(dict(model.named_parameters())).index(name)]
        if index in state["state"]:
            moments = {k: v if k == "step" else F.pad(v, (0, GEOMETRY))
                       for k, v in state["state"][index].items()}
            state = {**state, "state": {**state["state"], index: moments}}
    model.load_state_dict(weights)
    optimizer.load_state_dict(state)


def _origin_weights(recent, like):
    """Aim for 1/4 of ranking mass on replay threats and chances.

    Keep every proposal within one origin at the same weight. Cap the
    adjustment so even a lone rare start cannot take over a new buffer.
    These are training origins only. No review scores tune the distribution.
    """
    # A legal replay start requires every car on the ground. That is
    # substantially harder to get in 3v3. Split the additional emphasis
    # between the observed mix and an equal share per represented mode.
    # Never delete examples or reduce any mode below its ordinary weight.
    source = [mode if flag else 0 for _, _, flags, mode in recent for flag in flags]
    freq = Counter(source)
    ordinary = freq.pop(0, 0)
    tactical = sum(freq.values())
    extra = max(0., ordinary/3.-tactical)
    factors = {k: min(3., 1.+.5*extra*(1./tactical + 1./(len(freq)*count)))
               for k, count in freq.items()}
    return like.new_tensor([factors.get(k, 1.) for k in source])


def _quality_loss(raw, target, origins=None):
    """Calibrate individual returns and directly compare same-start choices."""
    gain, log_var = raw[:, 0], raw[:, 1].clamp(-10., 10.)
    # A goal can move the scaled return by 60 while a useful touch moves
    # it by a fraction of one. Keep extra weight for decisive outcomes
    # without allowing one outlier to monopolize the clipped gradient.
    weight = 1.+(target.abs()/5.).clamp_max(3.)
    fit = F.smooth_l1_loss(gain, target, beta=.5, reduction="none")
    residual = (gain-target).detach()
    # Heavy-tailed uncertainty loss. A rare goal at low predicted variance
    # must not drown out either the gain fit or the generator update.
    noise = .5*log_var+torch.log1p(residual.square()*(-log_var).exp())

    # Reconstitute each intact quartet, with free driving at exactly zero.
    # Never compare actions from different scenes. Teach both which
    # proposal wins and when none improves on the driver's own decision.
    def gaps(v):
        group = F.pad(v.view(-1, COPIES-1), (1, 0))
        return group[:, :, None]-group[:, None, :]
    better = gaps(target)
    useful = better > .001/GAIN_SCALE
    # Evaluate the same risk-adjusted ordering shown in Brain, but only
    # train uncertainty from observed prediction errors.
    risk = .25*(.5*log_var.detach()).exp()
    margin = better.clamp_max(.25)-gaps(gain-risk)
    if origins is None:
        origins = raw.new_ones(len(better))
    pairs = useful*origins[:, None, None]
    rank = (F.relu(margin)*pairs).sum()/pairs.sum().clamp_min(1)
    cost = (weight*fit+.1*noise).view(-1, COPIES-1).mean(1)
    return (cost*origins).sum()/origins.sum().clamp_min(1)+.25*rank


class Planner:
    """Only train from the training split. The driver and Dynamics are detached."""
    def __init__(self, device, saved=None):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(900427)
            self.model = Advisor().to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.0006, weight_decay=.0001,
                                           fused=torch.device(device).type == "cuda")
        self.forecast_updates = self.groups = self.updates = 0
        self.calibration = deque(maxlen=64)
        self.responses = deque(maxlen=64)
        # A bounded, ephemeral buffer of detached features and measured
        # advantages. No held-out rows or raw replay state are stored.
        self.recent = deque(maxlen=32)
        if saved is not None:
            if saved["version"] != 1:
                raise ValueError("Unknown advisory model version")
            _restore(self.model, self.optimizer, saved)
            self.forecast_updates = saved["forecastUpdates"]
            self.groups, self.updates = saved["groups"], saved["updates"]
            self.calibration.extend(saved["calibration"])
            self.responses.extend(saved.get("responses", ()))

    @property
    def ready(self):
        return ready(self.updates, self.groups)

    def counts(self):
        return counts(self.updates, self.groups)

    def state(self):
        return dict(version=1, **self.counts(), forecastUpdates=self.forecast_updates,
                    model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    calibration=list(self.calibration), responses=list(self.responses))

    def report(self):
        rows = []
        for i, horizon in enumerate(HORIZONS):
            n, ball, car, eb, ec, m, other, eo, base = (
                sum(row[i][j] for row in self.calibration) for j in range(9))
            rows.append(dict(ms=round(horizon*1000), samples=int(n), others=int(m),
                             ball=ball/n if n else None, car=car/n if n else None,
                             ballError=eb/n if n else None, carError=ec/n if n else None,
                             other=other/m if m else None, otherError=eo/m if m else None,
                             otherBase=base/m if m else None))
        responses = []
        for i, horizon in enumerate(HORIZONS):
            pairs, correct, error, base = (sum(r[i][j] for r in self.responses) for j in range(4))
            responses.append(dict(ms=round(horizon*1000), pairs=int(pairs), correct=correct,
                                  error=error/pairs if pairs else None, base=base/pairs if pairs else None))
        return dict(version=1, **self.counts(), forecastUpdates=self.forecast_updates,
                    calibration=rows, responses=responses)

    @torch.no_grad()
    def validate(self, batch, hidden, output, labels):
        estimated, _ = self.model.estimates(batch.x, hidden, batch.actions, output)
        actual = distances(output[0], batch.motion)
        valid = actual.isfinite().all(-1, keepdim=True)
        metrics = torch.cat((valid, actual, estimated), -1).masked_fill(~valid, 0.).sum(0)
        cars = self.model.cars(batch.x, hidden, batch.actions)
        extra = players.metrics(cars, labels) if labels is not None else metrics.new_zeros(3, 4)
        self.calibration.append(torch.cat((metrics, extra), 1).tolist())

    @torch.no_grad()
    def validate_responses(self, batch, hidden, cars, *, copies=8):
        """Compare held-out forced controls with identical follow-up policies."""
        if len(batch.x):
            predicted = self.model.cars(batch.x, hidden, batch.actions)[0]
            # Copy zero adapts even within the prefix. Its full command sequence
            # would be unknown at ranking time. Only test committed proposals.
            scores = players.response_metrics(predicted, cars, batch, copies, skip_driver=True).tolist()
            if not all(isfinite(v) for row in scores for v in row):
                raise FloatingPointError("Invalid rival response forecast")
            self.responses.append(scores)

    def _step(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()

    @torch.enable_grad()
    def learn(self, batch, hidden, output, labels, *, imitate=True, grouped=False, paired=False):
        # Train the error estimate on the miss *before* the dynamics update.
        predicted = tuple(v.detach() for v in output)
        errors, _ = self.model.estimates(batch.x, hidden, batch.actions, predicted)
        actual = distances(predicted[0], batch.motion)
        valid = actual.isfinite()
        residual = (errors-actual.nan_to_num())/self.model.scales
        loss = residual.square().masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(1)
        if labels is not None:
            # Keep a learning signal for raw predictions beyond a wall.
            cars = self.model.cars(batch.x, hidden, batch.actions, training_target=True)
            loss = loss+players.objective(cars, labels)
            if grouped:
                # In the matched planner simulations, only the 200 ms prefix
                # differs. PPO also explores after the prefix, so those labels
                # are less informative about its specific effect.
                weight = 1. if paired else .25
                loss = loss+weight*players.response_loss(cars[0], labels, batch, COPIES)
        if imitate:
            loss = loss+self.model.imitation(batch.x, hidden, batch.actions)
        self._step(loss)
        self.forecast_updates += 1

    @torch.no_grad()
    def propose(self, x, hidden, actions):
        from league_shadow import alternatives
        # Rotate through all seven proposals, independently of their estimated
        # merit. The scorer needs evidence about bad and good plays alike.
        learned = self.model.commands(x, hidden).cpu().numpy()
        names, options = alternatives(x.cpu().numpy(), actions.cpu().numpy(), learned)
        options = torch.as_tensor(options, device=x.device)
        i = torch.arange(len(x), device=x.device)
        j = 1+(i[:, None]+self.updates+2*torch.arange(3, device=x.device)) % 7
        # Keep two rotating slots. Whenever a contact option is available,
        # test at least one of them without duplicating another proposal.
        aim = torch.as_tensor((names[:, 7] == "shoot") | (names[:, 7] == "clear"), device=x.device)
        strike = torch.as_tensor(names[:, 5] == "strike", device=x.device)
        tried = (aim & (j == 7).any(1)) | (strike & (j == 5).any(1))
        j[:, 2] = torch.where(~tried & (aim | strike), torch.where(aim, 7, 5), j[:, 2])
        return options[i[:, None], j]

    @torch.no_grad()
    def fit_pairs(self, dynamics, samples, *, kinds=None, mode=None):
        """Inputs are from before the choice, labels from matched physics only."""
        x, hidden, driver, commands, returns = samples
        n = len(x)
        if kinds is not None and len(kinds) != n:
            raise ValueError("Expected one training kind per matched origin")
        if mode is not None and mode not in (1, 2, 3):
            raise ValueError("Unknown training mode")
        tactical = (False,)*n if kinds is None else tuple(k in TACTICAL for k in kinds)
        sx, sh, sa = (t.repeat_interleave(3, 0) for t in (x, hidden, driver))
        prefix = commands.flatten(0, 1)
        predicted = dynamics(sx, sh, prefix)
        features = self.model.features(sx, sh, sa, prefix, predicted)[0]
        diff = returns[:, 1:]-returns[:, :1]
        # Rewards are small for most choices. Predict gain in scaled units,
        # with a separate conditional variance trained on detached residuals.
        self.recent.append((features, diff.flatten()/GAIN_SCALE, tactical, mode))
        inputs, target = (torch.cat([row[i] for row in self.recent]) for i in (0, 1))
        weights = _origin_weights(self.recent, target)
        margin, best = diff.max(1)
        improved = commands[torch.arange(n, device=x.device), best]
        with torch.enable_grad():
            raw = self.model.quality(inputs)
            # Only promote a demonstrated improvement over closed-loop driving.
            teach = self.model.imitation(x, hidden, improved, (margin > .001)*weights[-n:])
            self._step(_quality_loss(raw, target, weights)+teach)
        self.groups += n
        self.updates += 1
