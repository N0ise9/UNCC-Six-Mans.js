"""Independent eight-control PPO for simulator practice.

Workers use only NumPy and a per-match Generator. The learner owns its Torch
model and optimizer. It never updates the motor that proposed the reference.
"""
from copy import deepcopy
from math import isfinite, log

import numpy as np

from arena import Controls
from match_plans import PLAN_WIDTH
from match_policy import WIDTH
from match_rotation import SIGNALS
from match_routes import ROUTE_WIDTH


# Previous controls, flip availability, then the proposed controls.
INPUTS = WIDTH + SIGNALS + PLAN_WIDTH + ROUTE_WIDTH + 17
HIDDEN = 96
OUTPUTS = 14  # five Gaussian means and scales, three toggle logits, value
SHAPES = ((HIDDEN, INPUTS), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,),
          (OUTPUTS, HIDDEN), (OUTPUTS,))
LOG_SCALE = log(.14)
TOGGLES = np.array([log(p/(1.-p)) for p in (.01, .05, .02)], np.float32)
MAX_KL = .025


def _parameters(output, tanh):
    # The same operations for one NumPy row or a batch of Torch tensors.
    mean = 1.1*tanh(output[..., :5])
    log_std = LOG_SCALE + tanh(output[..., 5:10])
    logits = 9.*tanh(output[..., 10:13]/9.)
    return mean, log_std, logits


def _controls(reference, action):
    # Scale toward the *farther* endpoint. Even a saturated reference can
    # reach either extreme, and its inward gradient doesn't vanish there.
    axes = reference[:5]
    moved = np.clip(axes + action[:5]*(1.+np.abs(axes)), -1., 1.)
    return Controls(*map(float, moved), *map(bool, reference[5:] != action[5:]))


def sample(weights, x, rng):
    """Sample once per motor interval. None selects deterministic inference."""
    if (x.shape != (INPUTS,) or x.dtype != np.float32 or not np.isfinite(x).all()
            or np.any(np.abs(x[-8:-3]) > 1.) or not np.all((x[-3:] == 0.) | (x[-3:] == 1.))):
        raise ValueError("Invalid raw control observation or reference")
    w1, b1, w2, b2, w3, b3 = weights
    hidden = np.tanh(w1 @ x + b1)
    output = w3 @ np.tanh(w2 @ hidden + b2) + b3
    if output.shape != (OUTPUTS,) or not np.isfinite(output).all():
        raise ValueError("Invalid raw policy output")
    mean, log_std, shift = _parameters(output, np.tanh)
    logits = TOGGLES + shift
    if rng is None:
        action = np.concatenate((mean, logits >= 0.))
        return _controls(x[-8:], action), None
    analog = mean + np.exp(log_std)*rng.standard_normal(5, dtype=np.float32)
    toggled = rng.random(3) < 1./(1.+np.exp(-logits))
    action = np.concatenate((analog, toggled))
    # Keep the exact latent sample and behavior distribution for PPO.
    # Clipping at the car's input limits is part of the environment.
    return _controls(x[-8:], action), (x.copy(), action, output)


def _batch(paths, gamma=.992, lam=.993):
    """Per-seat generalized advantage estimates, cut at every terminal."""
    rows = []
    for path in paths:
        following = trace = 0.
        for (x, action, output), reward, done in reversed(path):
            if done:
                following = trace = 0.
            value = float(output[-1])
            trace = float(reward) + gamma*following - value + gamma*lam*trace
            rows.append((x, action, output, trace, trace+value))
            following = value
    if not rows:
        raise ValueError("No raw control decisions")
    arrays = tuple(np.asarray(column, np.float32) for column in zip(*rows))
    for a, dims in zip(arrays, ((INPUTS,), (8,), (OUTPUTS,), (), ()), strict=True):
        if a.shape[1:] != dims or not np.isfinite(a).all():
            raise ValueError("Invalid raw control path")
    buttons = arrays[1][:, 5:]
    if not np.all((buttons == 0.) | (buttons == 1.)):
        raise ValueError("Invalid button sample")
    return arrays


class Learner:
    """One separate optimizer, network and update counter per trainer."""
    def __init__(self, device, state=None):
        import torch
        from torch import nn
        # Allocate and seed on CPU. Do not reseed the main actor or CUDA.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(230917)
            self.model = nn.Sequential(nn.Linear(INPUTS, HIDDEN), nn.Tanh(),
                                       nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
                                       nn.Linear(HIDDEN, OUTPUTS))
            nn.init.zeros_(self.model[-1].weight)
            nn.init.zeros_(self.model[-1].bias)
        self.model.to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=2.5e-4)
        self.steps = 0
        self.bias = torch.as_tensor(TOGGLES, device=device)
        if state is not None:
            if (state.get("version") != 1 or type(state.get("steps")) is not int or state["steps"] < 0):
                raise ValueError("Invalid raw policy checkpoint")
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
            self.steps = state["steps"]
            self._validate()

    def _validate(self):
        import torch
        group, = self.optimizer.param_groups
        if (not all(isfinite(v) for v in (group["lr"], group["eps"], group["weight_decay"], *group["betas"]))
                or not 0 < group["lr"] < 1 or not 0 < group["eps"] < 1
                or not all(0 <= b < 1 for b in group["betas"])):
            raise ValueError("Invalid raw optimizer settings")
        tensors = list(self.model.parameters())
        if self.steps and len(self.optimizer.state) != len(tensors):
            raise ValueError("Incomplete raw optimizer state")
        for p, values in self.optimizer.state.items():
            if not {"step", "exp_avg", "exp_avg_sq"} <= values.keys():
                raise ValueError("Incomplete raw optimizer moments")
            for k, value in values.items():
                shape = () if k == "step" else p.shape
                if not torch.is_tensor(value) or value.shape != shape:
                    raise ValueError("Invalid raw optimizer tensor")
                tensors.append(value)
            if (values["exp_avg_sq"] < 0).any().item():
                raise ValueError("Invalid raw optimizer variances")
        if any(not torch.isfinite(v).all().item() for v in tensors):
            raise ValueError("Non-finite raw policy checkpoint")

    def state(self):
        return dict(version=1, steps=self.steps, model=deepcopy(self.model.state_dict()),
                    optimizer=deepcopy(self.optimizer.state_dict()))

    def export(self):
        weights = tuple(p.detach().cpu().numpy().copy() for p in self.model.parameters())
        if tuple(w.shape for w in weights) != SHAPES or not all(np.isfinite(w).all() for w in weights):
            raise ValueError("Invalid raw policy weights")
        return weights

    def _distribution(self, output):
        import torch
        from torch.distributions import Normal, Bernoulli
        mean, log_std, shift = _parameters(output, torch.tanh)
        return (Normal(mean, log_std.exp(), validate_args=False),
                Bernoulli(logits=shift+self.bias, validate_args=False))

    def update(self, paths):
        import torch
        from torch.nn import functional as F
        from torch.distributions import kl_divergence

        x, action, old, adv, targets = (torch.as_tensor(a, device=self.bias.device) for a in _batch(paths))
        adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(.03)
        previous = self._distribution(old)

        def likelihood(dist):
            return dist[0].log_prob(action[:, :5]).sum(1) + dist[1].log_prob(action[:, 5:]).sum(1)

        def divergence(dist):
            return sum(kl_divergence(a, b).sum(1) for a, b in zip(previous, dist)).mean().item()

        def objectives(output):
            dist = self._distribution(output)
            ratio = (likelihood(dist)-old_log).clamp(-16., 16.).exp()
            policy = -torch.minimum(ratio*adv, ratio.clamp(.82, 1.18)*adv).mean()
            critic = F.smooth_l1_loss(output[:, -1], targets)
            entropy = sum(d.entropy().sum(1) for d in dist).mean()
            return policy, critic, entropy, ratio

        old_log = likelihood(previous)
        with torch.no_grad():
            if not divergence(self._distribution(self.model(x))) <= MAX_KL:
                raise ValueError("Raw action batch is stale or invalid")
        params = tuple(self.model.parameters())
        for _ in range(4):
            policy, critic, entropy, _ = objectives(self.model(x))
            loss = policy + .5*critic - .001*entropy
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, .75, error_if_nonfinite=True)
            # Bound the actual change in the joint distribution. If a step
            # crosses the budget, shorten that Adam step without accumulating
            # any extra moments. Never train another epoch past the limit.
            with torch.no_grad():
                before = [p.clone() for p in params]
                moments = deepcopy(self.optimizer.state_dict())
                self.optimizer.step()
                for attempt in range(9):
                    if divergence(self._distribution(self.model(x))) <= MAX_KL:
                        break
                    for p, prior in zip(params, before):
                        p.lerp_(prior, .5)
                else:
                    for p, prior in zip(params, before):
                        p.copy_(prior)
                    self.optimizer.load_state_dict(moments)
                if attempt:
                    break

        with torch.no_grad():
            policy, critic, entropy, ratio = objectives(self.model(x))
            metrics = dict(decisions=len(x), policyLoss=policy.item(), valueLoss=critic.item(),
                           entropy=entropy.item(), clipPct=100.*((ratio-1.).abs() > .18).float().mean().item())
        if not all(isfinite(v) for v in metrics.values()):
            raise ValueError("Non-finite raw policy statistics")
        self.steps += 1
        return metrics
