"""Candidate drivers for matched Rocket League architecture trials.

Every policy receives exactly the same causal observation. The optional
temporal input contains six prior 15 Hz observations for this seat, oldest
first. Missing prefixes are zero and no state survives the supplied window.
"""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from league_design_cpu import (ATTENTION, BITS, DEMO, ENTITIES, GLOBAL, HEADS,
                               HISTORY, KEY, LATENT, MOTION, NAMES, PRESENT,
                               ROLES, TEMPORAL)
from match_freedom import INPUTS, PRESSES, SHAPES


@lru_cache(maxsize=8)
def _motion_index(device):
    return torch.as_tensor(MOTION, device=device)


def motion(x):
    """Gather the current physical sample before making any control choice."""
    if x.shape[-1] != INPUTS:
        raise ValueError("Invalid driver observation")
    state = x.index_select(-1, _motion_index(x.device))
    return torch.cat((state, torch.ones_like(state[..., :1])), -1)


class Policy(nn.Module):
    """One shared action interface, including the PPO log scales and value."""

    def __init__(self, name):
        super().__init__()
        if name not in NAMES:
            raise ValueError("Unknown architecture")
        self.name = name
        width = self.width = 96 if name == "baseline" else 128
        attention = name in ATTENTION
        self.input = nn.Linear(len(GLOBAL) if attention else INPUTS, width)
        self.hidden = nn.Linear(width, width)
        if name != "baseline":
            self.residual = nn.Linear(width, width)
        self.actor = nn.Linear(width, 13)
        # Suppress extreme initial pitch or roll without freezing the trunk.
        # The caller adds the common Bernoulli prior and analog log scale.
        with torch.no_grad():
            self.actor.weight.mul_(.1)
            self.actor.bias.zero_()
        self.critic = nn.Sequential(nn.Linear(width, 64), nn.Tanh(), nn.Linear(64, 1))
        if attention:
            self.register_buffer("indices", torch.tensor(GLOBAL), persistent=False)
            self.register_buffer("seats", torch.tensor(ENTITIES.ravel()), persistent=False)
            self.register_buffer("roles", torch.tensor(ROLES), persistent=False)
            self.entity = nn.Linear(64, 2*LATENT)
            self.query = nn.Linear(width, LATENT)
            self.pool = nn.Linear(LATENT, width)
        if name in TEMPORAL:
            self.register_buffer("signals", torch.tensor(MOTION), persistent=False)
            if name == "gru":
                # With no bias, an all-zero prefix preserves a zero initial
                # state. The recurrent parameters learn from ordered samples
                # even when training examples are shuffled across games.
                self.memory = nn.GRU(32, 64, batch_first=True, bias=False)
                self.trace = nn.Linear(64, width)
            else:
                self.trace = nn.Linear(HISTORY[0]*HISTORY[1], width)
        if name == "joint":
            self.register_buffer("bits", torch.tensor(BITS), persistent=False)
            self.register_buffer("prior", torch.tensor(PRESSES), persistent=False)
            # Every combination can make a continuous, state-dependent
            # correction to all five axes. No action table or quantization.
            self.condition = nn.Linear(width, 8*5)
            with torch.no_grad():
                self.condition.weight.mul_(.05)
                self.condition.bias.zero_()

    def _attention(self, x, h):
        tokens = x.index_select(1, self.seats).view(len(x), 6, 63)
        valid = ((tokens[..., PRESENT] > .5) & (tokens[..., DEMO] < .5)) | (self.roles == 0)
        roles = self.roles[None, :, None].expand(len(x), -1, -1)
        encoded = torch.tanh(self.entity(torch.cat((tokens, roles), 2)))
        key, value = encoded.view(len(x), 6, 2, HEADS, KEY).unbind(2)
        query = self.query(h).view(len(x), 1, HEADS, KEY)
        score = (key*query).sum(-1)*(KEY**-.5)
        # The ball is always the first token, including in an empty field.
        weights = score.masked_fill(~valid[..., None], -torch.inf).softmax(1)
        return self.pool((weights[..., None]*value).sum(1).flatten(1))

    def _temporal(self, x, history):
        current = x.index_select(1, self.signals)
        valid = history[..., 31:32]
        motion_delta = (current[:, None]-history[..., :31])*valid
        changes = torch.cat((motion_delta, valid), 2)
        if self.name == "gru":
            _, final = self.memory(changes)
            return self.trace(final[0])
        return self.trace(changes.flatten(1))

    def _offset(self, hidden, buttons):
        index = ((buttons > .5)*self.bits).sum(1)
        adjustments = self.condition(hidden).view(len(hidden), 8, 5)
        return adjustments.gather(1, index[:, None, None].expand(-1, 1, 5)).squeeze(1)

    def actions(self, hidden, buttons):
        """Raw means conditional on the chosen jump, boost and slide buttons."""
        raw = F.linear(hidden, self.actor.weight[:5], self.actor.bias[:5])
        return raw+self._offset(hidden, buttons) if self.name == "joint" else raw

    def analog(self, hidden, raw, buttons):
        """Use observed buttons for imitation and sampled buttons for PPO."""
        return self.actions(hidden, buttons) if self.name == "joint" else raw[:, :5]

    def forward(self, x, history, *, inspect=False):
        if x.ndim != 2 or x.shape[1] != INPUTS or history.shape != (len(x), *HISTORY):
            raise ValueError("Expected a batch of observations and six motion samples per car")
        if self.name == "baseline":
            first = torch.tanh(self.input(x))
            h = torch.tanh(self.hidden(first))
        else:
            if self.name in ATTENTION:
                h = self.input(x.index_select(1, self.indices))
                h = h+self._attention(x, h)
            else:
                h = self.input(x)
            if self.name in TEMPORAL:
                h = h+self._temporal(x, history)
            first = F.layer_norm(h, (self.width,))
            r = self.hidden(first)
            h = F.layer_norm(h+self.residual(F.silu(r)), (self.width,))
        policy = self.actor(h)
        if self.name == "joint":
            pressed = 9*torch.tanh(policy[:, 10:13]/9)+self.prior >= 0
            policy = torch.cat((policy[:, :5]+self._offset(h, pressed), policy[:, 5:]), 1)
        # A value regression step alone cannot change an action. Only the
        # action, representation and prediction losses update the driver.
        value = self.critic(h.detach())
        output = torch.cat((policy, value), 1)
        return (output, h, first) if inspect else (output, h)

    def export(self):
        """Own all arrays, preserving a frozen candidate during future updates."""
        weights = {key: value.detach().float().cpu().numpy().copy()
                   for key, value in self.state_dict().items()}
        return dict(version=1, name=self.name, weights=weights)


@torch.no_grad()
def warm_start(model, state):
    """Transfer only the compatible baseline and release its old air lock."""
    if model.name != "baseline":
        return
    keys = ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias")
    if (set(state) != set(keys) or any(not isinstance(state[k], torch.Tensor)
            or tuple(state[k].shape) != shape or not torch.isfinite(state[k]).all()
            for k, shape in zip(keys, SHAPES, strict=True))):
        raise ValueError("Invalid legacy driver state")
    for layer, prefix in ((model.input, "0"), (model.hidden, "2"), (model.actor, "4")):
        layer.weight.copy_(state[prefix+".weight"][:layer.out_features])
        layer.bias.copy_(state[prefix+".bias"][:layer.out_features])
    model.actor.weight[2:5].zero_()
    model.actor.bias[2:5].zero_()
