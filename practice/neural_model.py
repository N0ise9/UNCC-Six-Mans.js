"""Shared, team-relative observations and a policy over actual controller inputs."""
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_features import (ACTOR_INPUTS, DEMOLISHED, FORECASTS, FRAME_WIDTHS, INPUTS, PRESENT,
                             BINS, EVENTS, KEY, PLAY, PLAYERS, RECURRENT, TRAITS, VALUE, CONTEXT_SHAPES,
                             VERSION, History, commands, expand_projection, projection_shapes)
from policy import publish_checkpoint


def motion_prior(x):
    """Estimate half a second of travel, allowing for a grounded turn."""
    cars = x[..., 38:133].unflatten(-1, (5, 19))
    # A turn rarely holds for the full window. Project the mean heading
    # 0.2 s into it. Air rotation alone cannot redirect momentum.
    angle = cars[..., 14] * (6 * .20) * cars[..., 16]
    c, s = angle.cos(), angle.sin()
    vx, vy, vz = cars[..., 3:6].unbind(-1)
    delta = torch.stack((vx * c - vy * s, vx * s + vy * c, vz), -1) * (2300 * .5)
    toward = x[..., None, 9:12] - cars[..., :3]
    gap = torch.linalg.vector_norm(toward, dim=-1).clamp_min(1 / 5200)
    projected = (delta * toward).sum(-1) / gap
    threshold = (.4 * torch.linalg.vector_norm(delta, dim=-1)).clamp_min(150.)
    scores = torch.stack((projected - threshold, torch.zeros_like(projected), -projected - threshold), -1)
    return (scores / 120).clamp(-4., 3.)


class Context(nn.Module):
    """Recompute a short gated recurrence from ordered, causal event summaries.

    Each sampled row carries its own sequence. Shuffled PPO batches, replays
    and single-seat inference therefore have identical recurrent state, even
    when a rollout or a checkpoint ends halfway through a possession.
    """
    def __init__(self):
        super().__init__()
        self.events = nn.Linear(EVENTS, 2 * RECURRENT, bias=False)
        self.player = nn.Linear(19 + TRAITS, KEY + VALUE, bias=False)
        self.query = nn.Linear(38 + RECURRENT, KEY, bias=False)
        self.merge = nn.Linear(RECURRENT + 2 * VALUE, 128, bias=False)
        nn.init.zeros_(self.merge.weight)

    def forward(self, x):
        events = x[..., PLAY].unflatten(-1, (BINS, EVENTS))
        gates, inputs = self.events(events).chunk(2, -1)
        # Start with a long retention time. Empty buckets are exact no-ops.
        update = (gates - 1.5).sigmoid() * (events[..., :1] > 0)
        values = inputs.tanh()
        state = torch.zeros_like(values[..., 0, :])
        for i in range(BINS):
            state = torch.lerp(state, values[..., i, :], update[..., i, :])
        cars = x[..., 38:133].unflatten(-1, (5, 19))
        traits = x[..., PLAYERS].unflatten(-1, (5, TRAITS))
        keys, players = self.player(torch.cat((cars, traits), -1)).split((KEY, VALUE), -1)
        query = self.query(torch.cat((x[..., :38], state), -1))
        scores = (query.unsqueeze(-2) * keys).sum(-1) * (KEY ** -.5)
        active = (x[..., PRESENT] == 1) & (x[..., DEMOLISHED] == 0)
        # Pool teammates and rivals separately. The extra zero-score choice
        # lets the policy attend to nobody, including a missing team in 1v1.
        weights = scores.clamp(-12., 12.).exp() * active
        def pool(section):
            w = weights[..., section, None]
            return (w * players[..., section, :]).sum(-2) / (1. + w.sum(-2))
        return self.merge(torch.cat((state, pool(slice(0, 2)), pool(slice(2, 5))), -1))


class Agent(nn.Module):
    """Independent categorical heads allow combinations of jump, boost and rotation."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(INPUTS, 256), nn.LayerNorm(256), nn.SiLU(),
                                   nn.Linear(256, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU())
        self.actor = nn.Linear(ACTOR_INPUTS, 24)
        self.value = nn.Linear(128, 1)
        self.future = nn.Linear(128, FORECASTS)
        self.context = Context()
        prior = torch.zeros(8, 3)
        prior[0, 2] = 1.
        prior[2:5, 1] = 1.
        prior[5:, 1] = torch.tensor([-2.8, -1., -2.])
        # The binary buttons never sample a third action.
        prior[5:, 2] = -1e9
        self.register_buffer("prior", prior)
        nn.init.orthogonal_(self.actor.weight, gain=.05)
        nn.init.zeros_(self.actor.bias)
        # Start with motion alone until supervised examples teach a correction.
        nn.init.zeros_(self.future.weight[9:])
        nn.init.zeros_(self.future.bias[9:])

    def encode(self, x):
        return self.trunk(x) + self.context(x)

    def forward(self, x, *, with_contact=False):
        hidden = self.encode(x)
        forecast = self.future(hidden)
        # Learn corrections when players turn, brake or otherwise change pace.
        movement = forecast[..., 9:24].unflatten(-1, (5, 3)) + motion_prior(x)
        future = torch.cat((forecast[..., :9], movement.flatten(-2)), -1)
        # The actor sees the prediction for each active car. Only the
        # observed future can supervise what these three categories mean.
        active = (x[..., PRESENT] == 1) & (x[..., DEMOLISHED] == 0)
        context = (movement.detach().softmax(-1) * active.unsqueeze(-1)).flatten(-2)
        # Predict whose touch comes next. The actor learns to use the
        # probabilities, never the ground-truth label or its gradient.
        if self.future.out_features == FORECASTS:
            contacts = forecast[..., 24:]
            context = torch.cat((context, contacts.detach().softmax(-1)), -1)
            if with_contact:
                future = torch.cat((future, contacts), -1)
        policy = self.actor(torch.cat((hidden, context), -1))
        return policy.view(-1, 8, 3) + self.prior, self.value(hidden).squeeze(-1), future

    def action_logits(self, x):
        # Traced rollout actors can drop the unused critic and replay outputs.
        return self.forward(x)[0]


def log_probs(logits, actions):
    log = F.log_softmax(logits, -1)
    chosen = log.gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(-1)
    entropy = -(log.exp() * log).sum((-1, -2))
    return chosen, entropy


def imitation_loss(logits, target):
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-1, reduction="sum")
    return loss / (target >= 0).sum().clamp_min(1)


class NeuralTeam:
    """Deterministic inference for an immutable CPU opponent or candidate."""
    def __init__(self, agent):
        self.agent = agent
        self.history = {}

    @torch.inference_mode()
    def __call__(self, frames, reset):
        rows, contexts = self.prepare(frames, reset)
        logits = self.agent.action_logits(torch.from_numpy(np.stack(rows)))
        return self.apply(contexts, logits.argmax(-1).tolist())

    def prepare(self, frames, reset):
        """Build rows locally even if multiple teams will share one neural call."""
        if reset:
            # A kickoff in an ongoing match keeps only player tendencies.
            continued = frames and any(frames[0].scores)
            self.history = {slot: (History(match=saved[0].match), None, None, None)
                            for slot, saved in self.history.items()} if continued else {}
        rows, contexts = [], []
        for frame in frames:
            saved = self.history.get(frame.me.id)
            memory, previous, last, control = saved or (History(), None, None, None)
            current = memory.observe(frame, control)
            if memory.fresh:
                previous = last = current
            contexts.append((frame.me.id, memory, last, current))
            rows.append(np.concatenate((current, previous)))
        return rows, contexts

    def apply(self, contexts, indices):
        actions = [commands(a) for a in indices]
        self.history = {slot: (memory, last, current, control)
                        for (slot, memory, last, current), control in zip(contexts, actions, strict=True)}
        return actions


def save_tensors(path: Path, data):
    """Atomic local checkpoint. No executable models or pickled modules."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(dict(data, version=VERSION), temp)
        publish_checkpoint(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _upgrade(record, version):
    """Widen both time slices in every learned copy and corresponding Adam moment."""
    # The original agent has 14 parameters in a single Adam group. v6
    # appended four memory parameters and v7 only widened the first layer.
    legacy = version < 6
    optimizer = record.get("optimizer")
    if optimizer is not None:
        groups = optimizer.get("param_groups") if isinstance(optimizer, dict) else None
        count = 14 if legacy else 14 + len(CONTEXT_SHAPES)
        if (not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict)
                or groups[0].get("params") != list(range(count)) or not isinstance(optimizer.get("state"), dict)):
            raise ValueError("Unexpected legacy Adam layout")

    copies = [record["agent"]]
    if "playing" in record:
        record["playing"] = dict(record["playing"])
        copies.append(record["playing"])
    positions = {"trunk.0.weight": 0, "actor.weight": 8, "future.weight": 12, "future.bias": 13}
    current = projection_shapes(VERSION)
    for key, shape in projection_shapes(version).items():
        if shape != current[key]:
            for weights in copies:
                weights[key] = torch.from_numpy(expand_projection(key, weights[key].numpy(), version))
        if optimizer is None:
            continue
        state = optimizer["state"].get(positions[key], {})
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in state:
                moment = state[name]
                if not isinstance(moment, torch.Tensor) or moment.shape != shape:
                    raise ValueError("Invalid legacy Adam projection")
                if shape != current[key]:
                    state[name] = torch.from_numpy(expand_projection(key, moment.numpy(), version))
    if legacy:
        # Zero residual for pre-memory agents only. Do not reset the trained
        # v6 memory or its moments, including the separate playing average.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(645)
            context = Context().state_dict()
        for weights in copies:
            weights.update(("context." + k, v.clone()) for k, v in context.items())
        if optimizer is not None:
            groups[0]["params"].extend(range(14, 14 + len(CONTEXT_SHAPES)))
    record["version"] = VERSION


def load_tensors(path: Path):
    if not 0 < path.stat().st_size < 32_000_000:
        raise ValueError("Invalid neural checkpoint size")
    record = torch.load(path, map_location="cpu", weights_only=True)
    version = record.get("version") if isinstance(record, dict) else None
    if type(version) is not int or version not in FRAME_WIDTHS:
        raise ValueError("Unrecognized neural checkpoint")
    weights = record.get("agent")
    for key, shape in projection_shapes(version).items():
        layer = weights.get(key) if isinstance(weights, dict) else None
        if not isinstance(layer, torch.Tensor) or layer.shape != shape:
            raise ValueError("Invalid neural projection")
    if version < 6:
        if set(weights).intersection(CONTEXT_SHAPES):
            raise ValueError("Unexpected context layers in legacy checkpoint")
    else:
        for key, shape in CONTEXT_SHAPES.items():
            if not isinstance(weights.get(key), torch.Tensor) or weights[key].shape != shape:
                raise ValueError("Invalid context projection")
    for t in weights.values():
        if not isinstance(t, torch.Tensor) or not torch.isfinite(t).all():
            raise ValueError("Invalid learned weights")
    if "playing" in record:
        playing = record["playing"]
        if (not isinstance(playing, dict) or "prior" not in playing or playing.keys() != weights.keys()
                or any(not isinstance(t, torch.Tensor) or t.shape != weights[k].shape
                       or t.dtype != weights[k].dtype or not torch.isfinite(t).all()
                       for k, t in playing.items())
                or not torch.equal(playing["prior"], weights["prior"])):
            raise ValueError("Invalid playing average")
    if version != VERSION:
        _upgrade(record, version)
    return record
