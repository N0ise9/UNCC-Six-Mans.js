"""Shared, team-relative observations and a policy over actual controller inputs."""
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from neural_features import INPUTS, VERSION, commands, expand_inputs, observe
from policy import publish_checkpoint


class Agent(nn.Module):
    """Independent categorical heads allow combinations of jump, boost and rotation."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(INPUTS, 256), nn.LayerNorm(256), nn.SiLU(),
                                   nn.Linear(256, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU())
        self.actor = nn.Linear(128, 24)
        self.value = nn.Linear(128, 1)
        self.future = nn.Linear(128, 9)
        prior = torch.zeros(8, 3)
        prior[0, 2] = 1.
        prior[2:5, 1] = 1.
        prior[5:, 1] = torch.tensor([-2.8, -1., -2.])
        # The binary buttons never sample a third action.
        prior[5:, 2] = -1e9
        self.register_buffer("prior", prior)
        nn.init.orthogonal_(self.actor.weight, gain=.05)
        nn.init.zeros_(self.actor.bias)

    def forward(self, x):
        hidden = self.trunk(x)
        return self.actor(hidden).view(-1, 8, 3) + self.prior, self.value(hidden).squeeze(-1), self.future(hidden)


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
        rows = []
        for frame in frames:
            current = observe(frame)
            previous, last = self.history.get(frame.me.id, (current, current))
            if frame.me.demolished:
                previous = last = current
            self.history[frame.me.id] = (last, current)
            rows.append(np.concatenate((current, previous)))
        logits, _, _ = self.agent(torch.from_numpy(np.stack(rows)))
        return [commands(a) for a in logits.argmax(-1).tolist()]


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
    if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] not in (1, VERSION):
        raise ValueError("Unrecognized neural checkpoint")
    if record["version"] == 1:
        # The original weights and Adam moments stay in their original
        # columns. Only the new local measurements start with zero weights.
        def extend(t):
            return torch.from_numpy(expand_inputs(t.numpy()))
        key = "trunk.0.weight"
        record["agent"][key] = extend(record["agent"][key])
        if "optimizer" in record:
            optimizer = record["optimizer"]
            first = optimizer["param_groups"][0]["params"][0]
            state = optimizer["state"].get(first, {})
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if name in state:
                    state[name] = extend(state[name])
        record["version"] = VERSION
    for t in record["agent"].values():
        if not torch.isfinite(t).all():
            raise ValueError("Invalid learned weights")
    return record
