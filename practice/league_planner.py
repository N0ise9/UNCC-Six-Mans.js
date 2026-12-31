"""Learn proposals and measured consequences outside the driving graph."""
from collections import deque
from math import isfinite

import torch
from torch import nn
import torch.nn.functional as F

from league_design_cpu import ENTITIES, PRESENT, DEMO
from league_planner_cpu import ERROR_SCALE, GAIN_SCALE, LAYERS, MODES, counts, ready
import league_world_cars as players
from league_branches import COPIES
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

    def features(self, x, hidden, driver, commands, predicted):
        errors, effect = self.estimates(x, hidden, commands, predicted)
        delta, other_error, _ = self.cars(x, hidden, commands)
        valid = (x[:, self.present] > .5) & (x[:, self.demo] < .5)
        others = torch.cat((delta.flatten(2)/2300., other_error/2300., valid[..., None]), -1)
        inputs = torch.cat((x[:, :32], driver, effect, (errors/self.scales).flatten(1),
                            (others*valid[..., None]).flatten(1)), 1)
        return inputs, errors, delta, other_error

    def forecast(self, x, hidden, driver, commands, predicted):
        inputs, *paths = self.features(x, hidden, driver, commands, predicted)
        value = self.quality(inputs)
        gain = GAIN_SCALE*value[:, 0]
        sigma = GAIN_SCALE*(.5*value[:, 1].clamp(-10., 10.)).exp()
        return gain, sigma, *paths


def distances(motion, target):
    error = motion-target
    return torch.stack((6000.*error[..., 7:10].norm(dim=-1),
                        2300.*error[..., :3].norm(dim=-1)), -1)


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
            self.model.load_state_dict(saved["model"])
            self.optimizer.load_state_dict(saved["optimizer"])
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
            cars = self.model.cars(batch.x, hidden, batch.actions)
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
        _, options = alternatives(x.cpu().numpy(), actions.cpu().numpy(), learned)
        options = torch.as_tensor(options, device=x.device)
        i = torch.arange(len(x), device=x.device)
        j = (i[:, None]+self.updates+2*torch.arange(3, device=x.device)) % 7
        return options[i[:, None], j+1]

    @torch.no_grad()
    def fit_pairs(self, dynamics, samples):
        """Inputs are from before the choice, labels from matched physics only."""
        x, hidden, driver, commands, returns = samples
        n = len(x)
        sx, sh, sa = (t.repeat_interleave(3, 0) for t in (x, hidden, driver))
        prefix = commands.flatten(0, 1)
        predicted = dynamics(sx, sh, prefix)
        features = self.model.features(sx, sh, sa, prefix, predicted)[0]
        diff = returns[:, 1:]-returns[:, :1]
        # Rewards are small for most choices. Predict gain in scaled units,
        # with a separate conditional variance trained on detached residuals.
        self.recent.append((features, diff.flatten()/GAIN_SCALE))
        inputs, target = (torch.cat(z) for z in zip(*self.recent))
        margin, best = diff.max(1)
        improved = commands[torch.arange(n, device=x.device), best]
        with torch.enable_grad():
            raw = self.model.quality(inputs)
            residual = raw[:, 0]-target
            log_var = raw[:, 1].clamp(-10., 10.)
            noise = log_var+residual.detach().square()*(-log_var).exp()
            # Only promote a demonstrated improvement over closed-loop driving.
            teach = self.model.imitation(x, hidden, improved, (margin > .001).float())
            self._step(residual.square().mean()+.1*noise.mean()+teach)
        self.groups += n
        self.updates += 1
