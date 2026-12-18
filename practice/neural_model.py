"""Shared, team-relative observations and a policy over actual controller inputs."""
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_features import (ACTOR_INPUTS, DEMOLISHED, FORECASTS, FRAME_WIDTHS, INPUTS, PRESENT,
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


class Agent(nn.Module):
    """Independent categorical heads allow combinations of jump, boost and rotation."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(INPUTS, 256), nn.LayerNorm(256), nn.SiLU(),
                                   nn.Linear(256, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU())
        self.actor = nn.Linear(ACTOR_INPUTS, 24)
        self.value = nn.Linear(128, 1)
        self.future = nn.Linear(128, FORECASTS)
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

    def forward(self, x):
        hidden = self.trunk(x)
        forecast = self.future(hidden)
        # Learn corrections when players turn, brake or otherwise change pace.
        movement = forecast[..., 9:].unflatten(-1, (5, 3)) + motion_prior(x)
        future = torch.cat((forecast[..., :9], movement.flatten(-2)), -1)
        # The actor sees the prediction for each active car. Only the
        # observed future can supervise what these three categories mean.
        active = (x[..., PRESENT] == 1) & (x[..., DEMOLISHED] == 0)
        context = (movement.detach().softmax(-1) * active.unsqueeze(-1)).flatten(-2)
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
        if reset:
            self.history.clear()
        rows, contexts = [], []
        for frame in frames:
            saved = self.history.get(frame.me.id)
            memory, previous, last, control = saved or (History(), None, None, None)
            current = memory.observe(frame, control)
            if memory.fresh:
                previous = last = current
            contexts.append((frame.me.id, memory, last, current))
            rows.append(np.concatenate((current, previous)))
        logits = self.agent.action_logits(torch.from_numpy(np.stack(rows)))
        actions = [commands(a) for a in logits.argmax(-1).tolist()]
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
    if version != VERSION:
        # Previous formats used a single Adam group in Agent.parameters() order.
        # Positions are fixed by the historical format, not by which
        # parameters happened to receive their first gradient first.
        optimizer = record.get("optimizer")
        positions = {"trunk.0.weight": 0, "actor.weight": 8, "future.weight": 12, "future.bias": 13}
        for key, position in positions.items():
            weights[key] = torch.from_numpy(expand_projection(key, weights[key].numpy(), version))
            if optimizer is None:
                continue
            index = optimizer["param_groups"][0]["params"][position]
            state = optimizer["state"].get(index, {})
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if name in state:
                    state[name] = torch.from_numpy(expand_projection(key, state[name].numpy(), version))
        record["version"] = VERSION
    for t in weights.values():
        if not torch.isfinite(t).all():
            raise ValueError("Invalid learned weights")
    return record
