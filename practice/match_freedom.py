"""Independent eight-control PPO for simulator practice.

Workers use only NumPy and a per-match Generator. The learner owns its Torch
model and optimizer. It never updates the motor that proposed the reference.
"""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, log
from numbers import Real
from typing import NamedTuple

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
PRESSES = np.array([log(p/(1.-p)) for p in (.045, .35, .08)], np.float32)
MAX_KL = .025
MAX_LESSONS = 256
MAX_PRIME = 8192


@dataclass(frozen=True, slots=True, eq=False)
class Direct:
    """An absolute-control actor. A plain tuple still denotes a residual actor."""
    weights: tuple[np.ndarray, ...]
    moves: object = None
    precision: bool = False
    # Design weights may be shared by many seats. Only an Adapter binds
    # the optional per-seat window, which is never part of a checkpoint.
    design: object = None
    motion_history: object = None


class _DirectRecord(NamedTuple):
    """Keep action semantics through worker serialization and seat rollouts."""
    x: np.ndarray
    action: np.ndarray
    output: np.ndarray


def history_shape(design):
    """Older designs share the six-row motion layout."""
    from league_design_cpu import HISTORY
    return getattr(design, "history_shape", HISTORY)


def _parameters(output, tanh):
    # The same operations for one NumPy row or a batch of Torch tensors.
    mean = 1.1*tanh(output[..., :5])
    log_std = LOG_SCALE + tanh(output[..., 5:10])
    logits = 9.*tanh(output[..., 10:13]/9.)
    return mean, log_std, logits


def _opening_action(action):
    """Precision around the calibrated run-up, full travel at either end.

    Small unintentional yaw or roll during a speed flip can miss the ball
    by hundreds of units. Leave a continuous path to both input limits.
    Buttons retain their exact sampled edges.
    """
    out = action.copy()
    axes = out[:5]
    # Aerial rotation compounds all the way through the landing. Even a
    # sustained .01 yaw bias can miss the offset kickoff after a speed flip.
    full = np.sign(axes)*np.clip((np.abs(axes)-.85)/.15, 0., 1.)
    axes[:2] = .02*axes[:2] + .98*full[:2]
    axes[2:] = .002*axes[2:] + .998*full[2:]
    return out


def _controls(reference, action):
    # Scale toward the *farther* endpoint. Even a saturated reference can
    # reach either extreme, and its inward gradient doesn't vanish there.
    axes = reference[:5]
    moved = np.clip(axes + action[:5]*(1.+np.abs(axes)), -1., 1.)
    return Controls(*map(float, moved), *map(bool, reference[5:] != action[5:]))


def _validate_observation(x, direct=False):
    if (not isinstance(x, np.ndarray) or x.shape != (INPUTS,)
            or x.dtype != np.float32 or not np.isfinite(x).all()
            or np.any(np.abs(x[-8:-3]) > 1.) or not np.all((x[-3:] == 0.) | (x[-3:] == 1.))):
        raise ValueError("Invalid raw control observation or reference")
    if direct and x[-8:].any():
        raise ValueError("Direct observations cannot contain reference controls")


def layers_for(weights, x):
    """The two hidden layers and output from one deterministic forward pass."""
    direct = isinstance(weights, Direct)
    _validate_observation(x, direct)
    if direct and weights.design is not None:
        history = weights.motion_history
        if history is None:
            history = np.zeros(history_shape(weights.design), np.float32)
        return weights.design.trace(x, history)
    w1, b1, w2, b2, w3, b3 = weights.weights if direct else weights
    hidden = np.tanh(w1 @ x + b1)
    second = np.tanh(w2 @ hidden + b2)
    output = w3 @ second + b3
    if output.shape != (OUTPUTS,) or not np.isfinite(output).all():
        raise ValueError("Invalid raw policy output")
    return hidden, second, output


def output_for(weights, x):
    """Policy distribution and state value, without consuming a random draw."""
    return layers_for(weights, x)[2]


def sample(weights, x, rng):
    """Sample once per motor interval. None selects deterministic inference."""
    direct = isinstance(weights, Direct)
    if direct and weights.design is not None and rng is not None:
        # A joint policy conditions its axes on the sampled buttons.
        # The GPU training sampler owns that distribution and likelihood.
        raise ValueError("Design CPU drivers require deterministic evaluation")
    output = output_for(weights, x)
    mean, log_std, shift = _parameters(output, np.tanh)
    logits = (PRESSES if direct else TOGGLES) + shift
    if rng is None:
        action = np.concatenate((mean, logits >= 0.))
        record = None
    else:
        analog = mean + np.exp(log_std)*rng.standard_normal(5, dtype=np.float32)
        buttons = rng.random(3) < 1./(1.+np.exp(-logits))
        action = np.concatenate((analog, buttons))
        # Keep the exact latent sample and behavior distribution for PPO.
        # Clipping at the car's input limits is part of the environment.
        record = _DirectRecord(x.copy(), action, output) if direct else (x.copy(), action, output)
    if direct:
        return Controls(*map(float, np.clip(action[:5], -1., 1.)), *map(bool, action[5:])), record
    # Kickoff flag and team-relative spawn rank from match_policy.read.
    # This is an environment action transform like clipping. PPO evaluates
    # the original latent sample, including its unmodified exploration noise.
    if x[13] and x[26] == 0.:
        action = _opening_action(action)
    return _controls(x[-8:], action), record


class Path(list):
    """A live window can end without the play ending. Bootstrap only the critic."""
    next_value = 0.


def _batch(paths, gamma=.992, lam=.993, *, direct=None, choices=None):
    """Per-seat generalized advantage estimates, cut at every terminal."""
    from match_moves import Record
    rows = []
    for path in paths:
        following = getattr(path, "next_value", 0.)
        trace = 0.
        for record, reward, done in reversed(path):
            if isinstance(record, Record):
                if choices is None:
                    raise ValueError("Movement records require a branch-aware optimizer")
                choices.append((len(rows), record.move))
                record = record.raw
            if direct is not None and isinstance(record, _DirectRecord) != direct:
                raise ValueError("Incompatible raw control trajectory")
            x, action, output = record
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
    if direct and arrays[0][:, -8:].any():
        raise ValueError("Direct paths cannot contain reference controls")
    return arrays


def _lesson_batch(lessons, *, direct=False, limit=MAX_LESSONS):
    """Encode examples in the actor's coordinates, separate from returns."""
    if not lessons:
        return None
    rows = []
    # Keep examples from across the match and bound memory on the learner.
    for i in np.linspace(0, len(lessons)-1, min(len(lessons), limit), dtype=int):
        x, target, weight = lessons[i]
        _validate_observation(x, direct)
        if (not isinstance(target, Controls) or not isinstance(weight, Real)
                or isinstance(weight, bool) or not isfinite(weight) or weight <= 0.):
            raise ValueError("Invalid control lesson target or weight")
        axes = (target.throttle, target.steer, target.pitch, target.yaw, target.roll)
        buttons = (target.jump, target.boost, target.handbrake)
        if (not all(isinstance(v, Real) and -1. <= v <= 1. for v in axes)
                or not all(v in (0, 1) for v in buttons)):
            raise ValueError("Invalid control lesson command")
        rows.append((x, axes+buttons, min(weight, 4.)))

    states, commands, weights = zip(*rows)
    x = np.stack(states)
    y = np.asarray(commands, np.float32)
    w = np.asarray(weights, np.float64)
    w /= w.sum()
    # match_policy.read encodes boost and wheel contact in slots 10 and 11.
    fuel, ground = x[:, 10] > 0., x[:, 11] > .5
    air = ~ground | (y[:, 5] == 1.)  # include the launch interval
    jump = ground | (x[:, -9] > .5) | (x[:, -12] > .5)  # flip or held jump
    # Boost overrides throttle. Ignore steering in the air and rotation on
    # the ground. Only imitation is masked, never sampling or the PPO loss.
    axes = np.column_stack((~(fuel & (y[:, 6] == 1.)), ground, air, air, air))
    buttons = np.column_stack((jump, fuel, ground))
    scale = np.empty_like(y)
    scale[:, :5] = axes / axes.sum(1, keepdims=True)
    if direct:
        # A flip needs two presses separated by a real release. Weight changes
        # against the last executed input, not the preceding (shuffled) row.
        # Bound rare-label amplification and keep ordinary hold/off examples.
        scale[:, :5] *= w[:, None]
        was_down = x[:, -12:-9] > .5
        down = y[:, 5:].astype(bool)
        # Emphasize both edges, especially the release between two jumps.
        # Rebalancing all "down" labels would also amplify held buttons.
        edges = np.where(down == was_down, 1., np.where(down, 3., 4.))
        valid = w[:, None] * buttons
        timed = valid * edges
        scale[:, 5:] = .30 * timed * (valid.sum(0) / np.maximum(timed.sum(0), 1e-12))
        return x, y, scale
    reference = x[:, -8:]
    # Keep the rare jump, boost and slide labels equally weighted. Repeated
    # idle frames provide little evidence for suppressing a button.
    active = (y[:, 5:] == 1.) | (reference[:, 5:] == 1.)
    scale[:, 5:] = (.10 / 3.) * buttons * np.where(active, 1., .25)
    scale *= w[:, None]
    y[:, :5] = (y[:, :5]-reference[:, :5]) / (1.+np.abs(reference[:, :5]))
    y[:, 5:] = y[:, 5:] != reference[:, 5:]
    return x, y, scale


def _imitation(output, bias, labels, scale):
    import torch
    from torch.nn import functional as F
    mean, _, shift = _parameters(output, torch.tanh)
    axes = F.smooth_l1_loss(mean, labels[:, :5], beta=.2, reduction="none")
    buttons = F.binary_cross_entropy_with_logits(shift+bias, labels[:, 5:], reduction="none")
    return (axes*scale[:, :5]).sum() + (buttons*scale[:, 5:]).sum()


class Learner:
    """One separate optimizer, network and update counter per trainer."""
    _version = 1
    _direct = False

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
        self.bias = torch.as_tensor(PRESSES if self._direct else TOGGLES, device=device)
        if state is not None:
            if (state.get("version") != self._version or type(state.get("steps")) is not int or state["steps"] < 0):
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
        return dict(version=self._version, steps=self.steps, model=deepcopy(self.model.state_dict()),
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

    def update(self, paths, *, lessons=()):
        return self._update(paths, lessons, 1.)

    def _update(self, paths, lessons, strength):
        import torch
        from torch.nn import functional as F
        from torch.distributions import kl_divergence

        from match_moves import Batch
        choices = []
        rows = _batch(paths, direct=self._direct, choices=choices)
        x, action, old, adv, targets = (torch.as_tensor(a, device=self.bias.device) for a in rows)
        adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(.03)
        strategy = getattr(self, "strategy", None)
        if choices and strategy is None:
            raise ValueError("Movement policy missing for collected choices")
        moves = Batch(strategy, choices, len(x), x.device) if choices else None
        previous = self._distribution(old)
        examples = _lesson_batch(lessons, direct=self._direct)
        batch = x
        if strength and examples is not None:
            states, labels, scale = (torch.as_tensor(a, device=self.bias.device) for a in examples)
            batch = torch.cat((x, states))
        n = len(x)
        lesson_count = len(batch)-n
        # A few run-up decisions can be lost among thousands of open-play
        # frames. Check their policy shift separately on either learner.
        opening = np.flatnonzero((rows[0][:, 13] == 1.) & (rows[0][:, 26] == 0.))
        opening = torch.as_tensor(opening, device=x.device, dtype=torch.long)

        def likelihood(dist, *, old=False):
            raw = dist[0].log_prob(action[:, :5]).sum(1) + dist[1].log_prob(action[:, 5:]).sum(1)
            return moves.likelihood(raw, old) if moves else raw

        def divergence(before, output):
            dist = self._distribution(output)
            return sum(kl_divergence(a, b).sum(1) for a, b in zip(before, dist))

        def within_budget(output):
            shifts = divergence(previous, output[:n])
            if moves:
                shifts = moves.divergence(shifts)
            kl = shifts.mean()
            if opening.numel():
                kl = torch.maximum(kl, shifts.index_select(0, opening).mean())
            if lesson_count:
                # Never let one source dilute the other's trust region.
                kl = torch.maximum(kl, divergence(lesson_prior, output[n:]).mean())
            if moves:
                kl = torch.maximum(kl, shifts.index_select(0, moves.indices).mean())
            return kl.item() <= MAX_KL

        def imitation(output):
            if not lesson_count:
                return output.new_zeros(())
            return _imitation(output[n:], self.bias, labels, scale)

        def objectives(output):
            dist = self._distribution(output)
            ratio = (likelihood(dist)-old_log).clamp(-16., 16.).exp()
            policy = -torch.minimum(ratio*adv, ratio.clamp(.82, 1.18)*adv).mean()
            critic = F.smooth_l1_loss(output[:, -1], targets)
            entropies = sum(d.entropy().sum(1) for d in dist)
            entropy = moves.entropy(entropies) if moves else entropies.mean()
            return policy, critic, entropy, ratio

        old_log = likelihood(previous, old=True)
        with torch.no_grad():
            initial = self.model(batch)
            if lesson_count:
                lesson_prior = self._distribution(initial[n:])
            if not within_budget(initial):
                raise ValueError("Raw action batch is stale or invalid")
        params = tuple(self.model.parameters())
        optimizers = [self.optimizer]
        if moves:
            params += tuple(strategy.model.parameters())
            optimizers.append(strategy.optimizer)
        for _ in range(4):
            output = self.model(batch)
            policy, critic, entropy, _ = objectives(output[:n])
            loss = policy + .5*critic - .001*entropy
            if lesson_count:
                # Clipped means/logits bound this term even for opposing
                # commands. Ramp it in when evidence is sparse.
                loss = loss + strength*.05*min(1., lesson_count/8.)*imitation(output)
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, .75, error_if_nonfinite=True)
            # Bound the actual change in the joint distribution. If a step
            # crosses the budget, shorten that Adam step without accumulating
            # any extra moments. Never train another epoch past the limit.
            with torch.no_grad():
                before = [p.clone() for p in params]
                moments = [deepcopy(opt.state_dict()) for opt in optimizers]
                for optimizer in optimizers:
                    optimizer.step()
                for attempt in range(9):
                    if within_budget(self.model(batch)):
                        break
                    for p, prior in zip(params, before):
                        p.lerp_(prior, .5)
                else:
                    for p, prior in zip(params, before):
                        p.copy_(prior)
                    for optimizer, state in zip(optimizers, moments):
                        optimizer.load_state_dict(state)
                if attempt:
                    break

        with torch.no_grad():
            output = self.model(batch)
            policy, critic, entropy, ratio = objectives(output[:n])
            metrics = dict(decisions=len(x), policyLoss=policy.item(), valueLoss=critic.item(),
                           entropy=entropy.item(), clipPct=100.*((ratio-1.).abs() > .18).float().mean().item(),
                           lessonSamples=lesson_count, lessonLoss=imitation(output).item())
        if moves:
            metrics.update(moves.metrics)
        if not all(isfinite(v) for v in metrics.values()):
            raise ValueError("Non-finite raw policy statistics")
        self.steps += 1
        return metrics


class DirectLearner(Learner):
    """Learn all eight controls and optionally select and adjust proposed moves."""
    _version = 2
    _direct = True

    def __init__(self, device, state=None):
        super().__init__(device, state)
        self.strategy = self.launches = self.memory = None
        self._fresh = state is None
        if self._fresh:
            import torch
            with torch.no_grad():
                self.model[-1].bias[0] = .9  # initial throttle ~.79

    def export(self):
        moves = self.strategy.export(self.launches, self.memory) if self.strategy is not None else None
        return Direct(super().export(), moves, precision=getattr(self, "precision", False))

    def update(self, paths, *, lessons=(), imitation=1.):
        if (not isinstance(imitation, Real) or isinstance(imitation, bool)
                or not isfinite(imitation) or imitation < 0.):
            raise ValueError("Invalid imitation multiplier")
        return self._update(paths, lessons, float(imitation))

    def button_check(self):
        """Score deterministic direct commands on the available verified sequences.

        This is a training diagnostic, never an independent performance test.
        Measure actual button edges, including extra presses on quiet frames.
        """
        if self.memory is None or not self.memory.entries:
            return None
        import torch
        x = np.concatenate([row[2] for row in self.memory.entries]).astype(np.float32)
        y = np.concatenate([row[3] for row in self.memory.entries])[:, 5:] > .5
        was = x[:, -12:-9] > .5
        valid = np.column_stack(((x[:, 11] > .5) | (x[:, -9] > .5) | was[:, 0],
                                 x[:, 10] > 0., x[:, 11] > .5))
        with torch.no_grad():
            out = self.model(torch.as_tensor(x, device=self.bias.device))
            now = (_parameters(out, torch.tanh)[2]+self.bias >= 0.).cpu().numpy()
        result = {}
        for i, key in enumerate(("jump", "boost", "slide")):
            press = ~was[:, i] & valid[:, i]
            release = was[:, i] & ~y[:, i] & valid[:, i]
            result[key] = dict(presses=int((press & y[:, i]).sum()),
                               matched=int((press & y[:, i] & now[:, i]).sum()),
                               extra=int((press & ~y[:, i] & now[:, i]).sum()),
                               releases=int(release.sum()), released=int((release & ~now[:, i]).sum()))
        return result

    def prime(self, lessons, epochs=16):
        """One-time distillation. Preserve PPO's optimizer, counter and RNG."""
        import torch
        if not self._fresh or self.steps:
            raise ValueError("Only a fresh direct policy can be primed")
        if type(epochs) is not int or epochs < 1 or not lessons:
            raise ValueError("Priming requires examples and positive epochs")
        rows = _lesson_batch(lessons, direct=True, limit=MAX_PRIME)
        device = self.bias.device
        x, labels, scale = (torch.as_tensor(a, device=device) for a in rows)
        # Train a copy. A failed fit cannot leave a partially initialized
        # driver, and the first PPO step starts with clean Adam moments.
        model = deepcopy(self.model)
        optimizer = torch.optim.Adam(model.parameters(), lr=.0025)
        rng = torch.Generator(device=device).manual_seed(57121)
        with torch.no_grad():
            initial = _imitation(model(x), self.bias, labels, scale).item()
        for _ in range(epochs):
            order = torch.randperm(len(x), device=device, generator=rng)
            for indices in order.chunk((len(x)+255)//256):
                # The example weights sum to one across the entire corpus.
                output = model(x[indices])
                loss = _imitation(output, self.bias, labels[indices], scale[indices]) * (len(x)/len(indices))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), .75, error_if_nonfinite=True)
                optimizer.step()
        with torch.no_grad():
            final = _imitation(model(x), self.bias, labels, scale).item()
        if not isfinite(initial) or not isfinite(final):
            raise ValueError("Non-finite direct policy calibration")
        if final < initial:
            self.model.load_state_dict(model.state_dict())
        self._fresh = False
        return dict(lessonSamples=len(x), initialLoss=initial, lessonLoss=min(initial, final), epochs=epochs)
