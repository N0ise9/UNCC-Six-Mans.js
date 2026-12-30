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
# kickoff flag, progress and which controller previously held this option.
STATE = 32 + 5*13
WIDTH = STATE + 11
SHAPES = ((32, WIDTH), (32,), (14, 32), (14,))
SPAWNS = (-2048, -256, 0, 256, 2048)
STEPS = 48
COMMIT = 4  # ordinary plan or independent run, about a quarter second at 15 Hz


def _valid_commands(a):
    return (np.max(np.abs(a[..., :5]), initial=0.) <= 1.
            and ((a[..., 5:] == 0.) | (a[..., 5:] == 1.)).all())


@dataclass(frozen=True, eq=False)
class Moves:
    launches: np.ndarray
    starts: np.ndarray
    actions: np.ndarray
    network: tuple
    # A bit is set only for a spawn where this frozen driver has demonstrated
    # the opening itself. Retain the full table for all other snapshots.
    direct_spawns: int = 0

    def arrays(self):
        return self.launches, self.starts, self.actions, *self.network

    def __post_init__(self):
        if type(self.direct_spawns) is not int or not 0 <= self.direct_spawns < 1 << len(SPAWNS):
            raise ValueError("Invalid direct kickoff selection")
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
    # An external event, e.g. a collision, can end an earlier saved move
    # before the current decision. This is telemetry, never a PPO sample.
    invalidated: bool = False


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
    from match_retention import nearby
    return nearby(starts, x)


def _bias(features):
    """Prior logits for starting a move, staying on it, or interrupting it.

    Include the previous choice in the observed state. A new random draw at
    every step must not turn a single flip into several unrelated attempts.
    Both alternatives remain available at every step, including mid-dodge.
    """
    launch, phase, prior = features[-3:]
    if launch:
        return 5.5, -8.
    gate = 4.5 if prior > 0 else -1.5 if prior < 0 else 2.1
    return gate, -6. if phase >= 0 or prior > 0 or features[STATE+5] else -5.


def _correct(features, adjustment):
    """Keep small changes precise while leaving the entire input range reachable.

    PPO uses the untransformed sample, just as for the kickoff. Don't amplify
    routine exploration into a full steering reversal or spoil a dodge angle.
    """
    if features[-3]:
        return _opening_action(adjustment)
    out = adjustment.copy()
    axes = out[:5]
    full = np.sign(axes)*np.clip((np.abs(axes)-1.)/.09, 0., 1.)
    axes[:] = .04*axes + .96*full
    return out


def center(move):
    """Conditional policy center and final button probabilities for the HUD."""
    proposal = move.features[STATE:STATE+8]
    mean, _, shift = _parameters(move.output, np.tanh)
    adjustment = np.concatenate((mean, np.zeros(3, np.float32)))
    chance = 1./(1.+np.exp(-(_bias(move.features)[1]+shift)))
    return _controls(proposal, _correct(move.features, adjustment)), np.where(proposal[5:], 1.-chance, chance)


class Sequence:
    """One car and one play. Reassess on every input, including during a flip."""
    def __init__(self):
        self.actions = None
        self.index = 0
        self.launch = self.attempted = False
        self.previous_velocity = None
        self.blocked = 0
        self.run = 0  # Positive for Academy, negative for independent control.
        self.plan = self.context = None
        self.invalidated = False

    def propose(self, library, x, f, role):
        self.invalidated = False
        if f.me.demolished:
            self.actions = None
            self.run = self.blocked = 0
            self.previous_velocity = self.context = None
            return None
        if f.kickoff:
            self.run = self.blocked = 0
            if role != 0:
                return None
            if not self.attempted:
                self.attempted = True
                line = round(f.me.pos[0]*f.me.direction)
                row = min(range(5), key=lambda i: abs(SPAWNS[i]-line))
                if abs(SPAWNS[row]-line) > 64 or np.linalg.norm(f.me.vel) > 300:
                    return None
                if library.direct_spawns & (1 << row):
                    self.actions = None
                    return None
                self.actions = library.launches[row]
                self.launch, self.index = True, 0
        else:
            self.attempted = False
            # A new collision changes the play. Discard the old continuation.
            changed = (self.previous_velocity is not None
                       and sum((a-b)**2 for a, b in zip(f.velocity, self.previous_velocity)) > 600**2)
            self.previous_velocity = f.velocity
            # Reconsider immediately on a new race, threat, or ball contact.
            context = (x[26], x[27])
            if self.launch or f.touched or changed or self.context != context:
                self.invalidated = self.actions is not None and not self.launch
                self.actions = None
                self.run = self.blocked = 0
            self.context = context
            self.launch = False
            if self.blocked:
                self.blocked -= 1
                return None
            if self.run:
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

    def choose(self, actor, x, f, role, rng, academy=None, *, plan=None, timed=False):
        if self.run > 0 and (plan != self.plan or (self.run >= COMMIT and not timed)):
            self.run = 0
        if self.run <= -COMMIT:
            self.run = 0
        self.plan = plan
        features = self.propose(actor.moves, x, f, role)
        if features is None:
            if academy is None or f.kickoff or f.me.demolished:
                self.run = 0
                return (*sample(actor, x, rng), None)
            # A freshly planned Academy movement is another candidate. It
            # never reaches the car without a new neural decision. A negative
            # phase distinguishes a new plan from a timed demonstration.
            from match_exchange import values
            features = np.empty(WIDTH, np.float32)
            features[:STATE] = x[:STATE]
            features[STATE:STATE+8] = values(academy)
            # Keep the phase negative for a live Academy plan. Distinguish
            # a fresh decision from either controller's ongoing movement.
            features[-3:] = 0., -1.+min(15, abs(self.run))/16., np.sign(self.run)
        w1, b1, w2, b2 = actor.moves.network
        out = w2 @ np.tanh(w1 @ features+b1) + b2
        gate, bias = _bias(features)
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
            command = _controls(features[STATE:STATE+8], _correct(features, adjustment))
            if self.actions is not None:
                self.index += 1
                if self.index >= len(self.actions):
                    self.actions = None
            else:
                self.run = max(0, self.run)+1
            record = None
            if rng is not None:
                from match_exchange import values
                record = _DirectRecord(x.copy(), np.array(values(command), np.float32), output_for(actor, x))
        else:
            self.actions = None
            if features[-2] >= 0:
                self.blocked = 0 if self.launch else 3
            if not self.launch and academy is not None:
                self.run = min(0, self.run)-1
            command, record = sample(actor, x, rng)
        move = Decision(features, out, bool(taken), adjustment, self.invalidated)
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
        self.gate, self.bias = torch.as_tensor([_bias(m.features) for m in moves], device=device).T
        self.before = self.dist(torch.as_tensor(np.stack([m.output for m in moves]), device=device))
        self.metrics = dict(offered=len(moves), chosen=sum(m.taken for m in moves),
                            runUps=sum(int(m.taken and m.features[-3]) for m in moves),
                            academy=sum(int(m.taken and m.features[-2] < 0) for m in moves),
                            interrupted=sum(int(not m.taken and m.features[-1] > 0) for m in moves))
        self.metrics["openPlay"] = self.metrics["chosen"]-self.metrics["runUps"]-self.metrics["academy"]
        saved = [m for m in moves if not m.features[-3] and m.features[-2] >= 0]
        self.metrics.update(
            savedOffered=sum(int(not m.features[-1]) for m in saved),
            savedStarted=sum(int(m.taken and not m.features[-1]) for m in saved),
            savedCompleted=sum(int(m.taken and m.features[-2] == (LENGTH-1)/LENGTH) for m in saved),
            savedInterrupted=sum(int(m.invalidated) for m in moves)
                             + sum(int(not m.taken and m.features[-1] > 0) for m in saved),
            academyContinued=sum(int(m.taken and m.features[-2] < 0 and m.features[-1] > 0) for m in moves),
            directContinued=sum(int(not m.taken and m.features[-1] < 0) for m in moves))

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
        # Keep exact joint entropy as the reported value, but decouple
        # exploration of the two branches from choosing between them. A
        # noisier steering distribution must not earn a higher selection rate.
        extra = gate.entropy()+gate.probs.detach()*(branch-raw.index_select(0, self.indices))
        return (raw.sum()+extra.sum())/len(raw)
