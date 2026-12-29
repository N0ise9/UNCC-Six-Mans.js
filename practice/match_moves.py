"""Learn whether to use, adjust or abandon a verified movement on each decision.

The library and Academy supply candidate controls from current observations.
Only the sampled control branch receives the policy gradient for its inputs.
"""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from match_freedom import (_controls, _opening_action, _parameters, _DirectRecord,
                           output_for, sample)
from match_retention import LENGTH, LIMIT


# Car, ball and race, teammate and opponent states, then the proposed input,
# kickoff flag, progress and whether this is a continuation.
STATE = 32 + 5*13
WIDTH = STATE + 11
SHAPES = ((32, WIDTH), (32,), (14, 32), (14,))
SPAWNS = (-2048, -256, 0, 256, 2048)
STEPS = 48


def _valid_commands(a):
    return (np.max(np.abs(a[..., :5]), initial=0.) <= 1.
            and ((a[..., 5:] == 0.) | (a[..., 5:] == 1.)).all())


@dataclass(frozen=True, eq=False)
class Moves:
    launches: np.ndarray
    starts: np.ndarray
    actions: np.ndarray
    network: tuple

    def arrays(self):
        return self.launches, self.starts, self.actions, *self.network

    def __post_init__(self):
        n = len(self.starts)
        shapes = ((5, STEPS, 8), (n, STATE), (n, LENGTH, 8), *SHAPES)
        if (n > LIMIT or tuple(a.shape for a in self.arrays()) != shapes
                or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in self.arrays())
                or not _valid_commands(self.launches) or not _valid_commands(self.actions)
                or not self.launches[:, 0, :].any(axis=1).all()):
            raise ValueError("Invalid movement library")
        for a in self.arrays():
            a.flags.writeable = False


@dataclass(frozen=True, eq=False)
class Decision:
    features: np.ndarray
    output: np.ndarray
    taken: bool
    adjustment: np.ndarray


@dataclass(frozen=True, eq=False)
class Record:
    # Preserve the original observation, visible command and baseline value
    # for the critic, dashboard and retention. PPO uses the branch metadata.
    raw: _DirectRecord
    move: Decision

    def __iter__(self):
        return iter(self.raw)

    def __getitem__(self, key):
        return self.raw[key]


def _nearby(starts, x):
    """Find an approach with compatible wheels, flip, heading and ball motion."""
    if not len(starts):
        return None
    delta = starts[:, :28] - x[:28]
    cost = (np.sum(delta[:, :10]**2, axis=1)
            + 4.*np.sum(delta[:, 15:21]**2, axis=1)
            + np.sum(delta[:, 21:28]**2, axis=1) + .15*delta[:, 10]**2)
    cost[(delta[:, 11:13] != 0.).any(axis=1) | (delta[:, 27] != 0.)] = np.inf
    best = int(cost.argmin())
    return best if cost[best] < .18 else None


def _bias(launch):
    # The launch has to survive roughly 35 independent decisions. Preserve
    # exact button edges initially, while leaving every alternative reachable.
    return (5.5, -8.) if launch else (1., -3.5)


def center(move):
    """Conditional policy center and final button probabilities for the HUD."""
    proposal = move.features[STATE:STATE+8]
    launch = bool(move.features[-3])
    mean, _, shift = _parameters(move.output, np.tanh)
    adjustment = np.concatenate((mean, np.zeros(3, np.float32)))
    if launch:
        adjustment = _opening_action(adjustment)
    chance = 1./(1.+np.exp(-(_bias(launch)[1]+shift)))
    return _controls(proposal, adjustment), np.where(proposal[5:], 1.-chance, chance)


class Sequence:
    """One car and one play. Reassess on every input, including during a flip."""
    def __init__(self):
        self.actions = None
        self.index = 0
        self.launch = self.attempted = False
        self.previous_velocity = None
        self.blocked = 0

    def propose(self, library, x, f, role):
        if f.me.demolished:
            self.actions = None
            return None
        if f.kickoff:
            if role != 0:
                return None
            if not self.attempted:
                self.attempted = True
                line = round(f.me.pos[0]*f.me.direction)
                row = min(range(5), key=lambda i: abs(SPAWNS[i]-line))
                if abs(SPAWNS[row]-line) > 64 or np.linalg.norm(f.me.vel) > 300:
                    return None
                self.actions = library.launches[row]
                self.launch, self.index = True, 0
        else:
            self.attempted = False
            # A new collision changes the play. Discard the old continuation.
            changed = (self.previous_velocity is not None
                       and sum((a-b)**2 for a, b in zip(f.velocity, self.previous_velocity)) > 600**2)
            self.previous_velocity = f.velocity
            if self.launch or f.touched or changed:
                self.actions = None
            self.launch = False
            if self.blocked:
                self.blocked -= 1
                return None
            if self.actions is None:
                row = _nearby(library.starts, x)
                if row is None:
                    return None
                self.actions, self.index = library.actions[row], 0
        if self.actions is None:
            return None
        proposal = self.actions[self.index]
        if self.launch and not proposal.any():
            self.actions = None
            return None
        features = np.empty(WIDTH, np.float32)
        features[:STATE] = x[:STATE]
        features[STATE:STATE+8] = proposal
        features[-3:] = self.launch, self.index/len(self.actions), self.index > 0
        return features

    def choose(self, actor, x, f, role, rng, academy=None):
        features = self.propose(actor.moves, x, f, role)
        if features is None:
            if academy is None or f.kickoff or f.me.demolished:
                return (*sample(actor, x, rng), None)
            # A freshly planned Academy movement is another candidate. It
            # never reaches the car without a new neural decision. A negative
            # phase distinguishes a new plan from a timed demonstration.
            from match_exchange import values
            features = np.empty(WIDTH, np.float32)
            features[:STATE] = x[:STATE]
            features[STATE:STATE+8] = values(academy)
            features[-3:] = 0., -1., 0.
        w1, b1, w2, b2 = actor.moves.network
        out = w2 @ np.tanh(w1 @ features+b1) + b2
        gate, bias = _bias(self.launch)
        odds = float(out[13])+gate
        taken = odds >= 0 if rng is None else rng.random() < 1./(1.+np.exp(-np.clip(odds, -60, 60)))
        adjustment = np.zeros(8, np.float32)
        if taken:
            mean, log_std, shift = _parameters(out, np.tanh)
            adjustment[:5] = mean
            if rng is None:
                adjustment[5:] = shift+bias >= 0
            else:
                adjustment[:5] += np.exp(log_std)*rng.standard_normal(5, dtype=np.float32)
                adjustment[5:] = rng.random(3) < 1./(1.+np.exp(-(shift+bias)))
            command = _controls(features[STATE:STATE+8], _opening_action(adjustment)
                                if self.launch else adjustment)
            if self.actions is not None:
                self.index += 1
                if self.index >= len(self.actions):
                    self.actions = None
            record = None
            if rng is not None:
                from match_exchange import values
                record = _DirectRecord(x.copy(), np.array(values(command), np.float32), output_for(actor, x))
        else:
            self.actions = None
            if features[-2] >= 0:
                self.blocked = 0 if self.launch else 3
            command, record = sample(actor, x, rng)
        move = Decision(features, out, bool(taken), adjustment)
        return command, Record(record, move) if record is not None else None, move


class Strategy:
    """Separate learned selector and precision corrections. Old checkpoints start here."""
    def __init__(self, device, state=None):
        import torch
        from torch import nn
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(97531)
            self.model = nn.Sequential(nn.Linear(WIDTH, 32), nn.Tanh(), nn.Linear(32, 14))
            nn.init.zeros_(self.model[-1].weight)
            nn.init.zeros_(self.model[-1].bias)
        self.model.to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.0004)
        if state is not None:
            self.model.load_state_dict(state["model"])
            self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
            tensors = [*self.model.parameters(), *(x for s in self.optimizer.state.values() for x in s.values())]
            if not all(torch.isfinite(x).all().item() for x in tensors):
                raise ValueError("Invalid movement parameters")

    def state(self):
        return dict(model=deepcopy(self.model.state_dict()), optimizer=deepcopy(self.optimizer.state_dict()))

    def export(self, launches, memory):
        starts, actions = memory.export()
        return Moves(launches, starts[:, :STATE].copy(), actions,
                     tuple(p.detach().cpu().numpy().copy() for p in self.model.parameters()))


class Batch:
    """Factor the on-policy likelihood into choice and selected controls."""
    def __init__(self, strategy, items, n, device):
        import torch
        self.model = strategy.model
        positions, moves = zip(*items)
        self.indices = torch.as_tensor(positions, device=device)
        self.features = torch.as_tensor(np.stack([m.features for m in moves]), device=device)
        self.adjustment = torch.as_tensor(np.stack([m.adjustment for m in moves]), device=device)
        self.taken = torch.as_tensor([float(m.taken) for m in moves], device=device)
        if (not torch.isfinite(self.features).all() or not torch.isfinite(self.adjustment).all()
                or not ((self.adjustment[:, 5:] == 0.) | (self.adjustment[:, 5:] == 1.)).all()):
            raise ValueError("Invalid movement sample")
        self.raw = torch.ones(n, device=device).index_copy_(0, self.indices, 1.-self.taken)
        self.gate, self.bias = torch.as_tensor([_bias(m.features[-3]) for m in moves], device=device).T
        self.before = self.dist(torch.as_tensor(np.stack([m.output for m in moves]), device=device))
        self.metrics = dict(offered=len(moves), chosen=sum(m.taken for m in moves),
                            runUps=sum(int(m.taken and m.features[-3]) for m in moves),
                            academy=sum(int(m.taken and m.features[-2] < 0) for m in moves),
                            interrupted=sum(int(not m.taken and m.features[-1]) for m in moves))
        self.metrics["openPlay"] = self.metrics["chosen"]-self.metrics["runUps"]-self.metrics["academy"]

    def dist(self, out=None):
        import torch
        from torch.distributions import Normal, Bernoulli
        if out is None:
            out = self.model(self.features)
        mean, log_std, shift = _parameters(out, torch.tanh)
        return (Bernoulli(logits=out[:, 13]+self.gate, validate_args=False),
                Normal(mean, log_std.exp(), validate_args=False),
                Bernoulli(logits=shift+self.bias[:, None], validate_args=False))

    def likelihood(self, raw, old=False):
        gate, analog, toggles = self.before if old else self.dist()
        branch = (analog.log_prob(self.adjustment[:, :5]).sum(1)
                  + toggles.log_prob(self.adjustment[:, 5:]).sum(1))
        return (raw*self.raw).index_add(0, self.indices, gate.log_prob(self.taken)+self.taken*branch)

    def divergence(self, raw):
        from torch.distributions import kl_divergence
        a, b, c = (kl_divergence(p, q) for p, q in zip(self.before, self.dist()))
        # Exact chain rule for a binary mixture, including the probability
        # of choosing independent controls instead of the proposed sequence.
        extra = a+self.before[0].probs*(b.sum(1)+c.sum(1)-raw.index_select(0, self.indices))
        return raw.index_add(0, self.indices, extra)

    def entropy(self, raw):
        gate, analog, toggles = self.dist()
        branch = analog.entropy().sum(1)+toggles.entropy().sum(1)
        extra = gate.entropy()+gate.probs*(branch-raw.index_select(0, self.indices))
        return (raw.sum()+extra.sum())/len(raw)
