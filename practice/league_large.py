"""Driving policy with fine motion history and multi-timescale attention."""
import torch
from torch import nn
from torch.nn import functional as F

from league_design_cpu import BITS, DEMO, ENTITIES, MOTION, PRESENT, ROLES
from league_large_cpu import (CONTEXT, DEPTH, EXPAND, EXTENDED_HISTORY, HEADS, HISTORY,
                              KEY, LAGS, LATENT, MEMORY_ROWS, NAME, PAD_COUNT, PAD_START,
                              PAD_STOP, SCALE, WIDTH)
from match_freedom import INPUTS, PRESSES


class Policy(nn.Module):
    """Independent attention pools prevent numerous pads from diluting a lone car."""

    name = NAME
    width = WIDTH
    history_shape = EXTENDED_HISTORY

    def __init__(self, *, memory=True):
        super().__init__()
        self.input = nn.Linear(len(CONTEXT), WIDTH)
        self.query = nn.Linear(WIDTH, 3*LATENT)
        self.entities = nn.Linear(64, 2*LATENT)
        self.pads = nn.Linear(16, 2*LATENT)
        self.temporal = nn.Linear(64, 2*LATENT)
        self.position = nn.Parameter(torch.empty(HISTORY[0], 2*LATENT))
        nn.init.normal_(self.position, std=.1)
        self.pool = nn.Linear(3*LATENT, WIDTH)
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(WIDTH, EXPAND), nn.SiLU(),
                                                  nn.Linear(EXPAND, WIDTH)) for _ in range(DEPTH))
        self.actor = nn.Linear(WIDTH, 13)
        self.condition = nn.Linear(WIDTH, 8*5)
        self.critic = nn.Sequential(nn.Linear(WIDTH, 128), nn.Tanh(), nn.Linear(128, 1))
        # Append to keep both optimizers' original parameter order on upgrade.
        self.plan = nn.Linear(WIDTH, 48)
        self.feedback = nn.Linear(48, WIDTH, bias=False)
        self.memory_enabled = memory
        if memory:
            # Append modules after the v2 weights. A standalone parameter
            # would be enumerated ahead of them by both optimizers.
            with torch.random.fork_rng(devices=[]):
                self.memory_query = nn.Linear(WIDTH, LATENT)
                self.memory = nn.Linear(HISTORY[1], 2*LATENT)
                self.memory_position = nn.Embedding(MEMORY_ROWS, 2*LATENT)
                nn.init.normal_(self.memory_position.weight, std=.1)
                self.memory_pool = nn.Linear(LATENT, WIDTH, bias=False)
                # The first update can teach the residual projection while
                # preserving every initial action and value estimate.
                nn.init.zeros_(self.memory_pool.weight)
        else:
            self.history_shape = HISTORY
        with torch.no_grad():
            self.actor.weight.mul_(.1)
            self.actor.bias.zero_()
            self.condition.weight.mul_(.05)
            self.condition.bias.zero_()
        for key, value in (("indices", CONTEXT), ("slots", ENTITIES.ravel()), ("roles", ROLES),
                           ("signals", MOTION), ("lag", LAGS), ("scale", SCALE),
                           ("bits", BITS), ("prior", PRESSES)):
            self.register_buffer(key, torch.tensor(value), persistent=False)

    def _entities(self, x):
        tokens = x.index_select(1, self.slots).view(len(x), 6, 63)
        valid = ((tokens[..., PRESENT] > .5) & (tokens[..., DEMO] < .5)) | (self.roles == 0)
        roles = self.roles[None, :, None].expand(len(x), -1, -1)
        return self.entities(torch.cat((tokens, roles), -1)), valid

    def _pads(self, x):
        raw = x[:, PAD_START:PAD_STOP].view(len(x), PAD_COUNT, 4)
        pos, size, waiting = raw.split((2, 1, 1), -1)
        me = x[:, None, :2]*self.scale
        delta = pos-me
        forward = x[:, None, 6:8]
        across = delta[..., 1:2]*forward[..., :1]-delta[..., :1]*forward[..., 1:]
        ball = me+x[:, None, 15:17]*(2*self.scale)
        intercept = x[:, None, 22:24]*self.scale
        tokens = torch.cat((raw, waiting <= 0., delta, pos-ball, pos-intercept,
                            delta.square().sum(-1, keepdim=True), (delta*forward).sum(-1, keepdim=True),
                            across, (delta*x[:, None, 3:5]).sum(-1, keepdim=True),
                            (1.-x[:, None, 10:11])*(size > 0.)), -1)
        return self.pads(tokens), size.squeeze(-1).abs() > .5

    def _timeline(self, x, history):
        past, valid = history[..., :31], history[..., 31:] > .5
        changes = (past[:, 1:]-past[:, :-1])*valid[:, :-1]
        lags = self.lag[None, :, None].expand(len(x), -1, -1)
        tokens = torch.cat((x.index_select(1, self.signals)[:, None]-past,
                            F.pad(changes, (0, 0, 1, 0)), lags, valid), -1)
        return self.temporal(tokens)+self.position, valid.squeeze(-1)

    @staticmethod
    def _attention(query, content, valid, record=None):
        key, value = content.tanh().view(len(query), -1, 2, HEADS, KEY).unbind(2)
        scores = (key*query[:, None]).sum(-1)*(KEY**-.5)
        # Zero the pool even for a fully absent roster or a fresh history.
        weights = scores.masked_fill(~valid[..., None], -1e4).softmax(1)*valid[..., None]
        if record is not None:
            record.append((weights, key, value))
        return (weights[..., None]*value).sum(1).flatten(1)

    def _offset(self, hidden, buttons):
        choice = ((buttons > .5)*self.bits).sum(-1)
        adjustments = self.condition(hidden).view(len(hidden), 8, 5)
        return adjustments.gather(1, choice[:, None, None].expand(-1, 1, 5)).squeeze(1)

    def actions(self, hidden, buttons):
        """Continuous stick means conditional on recorded or sampled buttons."""
        return F.linear(hidden, self.actor.weight[:5], self.actor.bias[:5])+self._offset(hidden, buttons)

    def analog(self, hidden, raw, buttons):
        return self.actions(hidden, buttons)

    def forward(self, x, history, *, inspect=False, activity=None, planning=False):
        if (x.ndim != 2 or x.shape[1] != INPUTS or not len(x)
                or history.shape not in ((len(x), *HISTORY), (len(x), *EXTENDED_HISTORY))):
            raise ValueError("Expected a batch of observations with a compatible history per car")
        short = history[:, :HISTORY[0]]
        h = self.input(x.index_select(1, self.indices))
        projection = F.layer_norm(h, (WIDTH,))
        queries = self.query(projection).view(len(x), 3, HEADS, KEY)
        record = [] if activity is not None else None
        context = torch.cat((self._attention(queries[:, 0], *self._entities(x), record),
                             self._attention(queries[:, 1], *self._pads(x), record),
                             self._attention(queries[:, 2], *self._timeline(x, short), record)), 1)
        if activity is not None:
            activity.update(pools=record, history=short, projection=h, queries=queries, context=context)
        h = h+self.pool(context)
        # Legacy examples have no summaries. Omitting this bias-free branch
        # has the same output as a window with four invalid summary rows.
        if self.memory_enabled and history.shape[1] == EXTENDED_HISTORY[0]:
            memory = history[:, HISTORY[0]:]
            valid = memory[..., -1] > 0.
            memory = memory.masked_fill(~valid[..., None], 0.)
            request = self.memory_query(projection).view(len(x), HEADS, KEY)
            content = self.memory(memory)+self.memory_position.weight
            pooled = self._attention(request, content, valid, record)
            delta = self.memory_pool(pooled)
            h = h+delta
            if activity is not None:
                activity.update(memory=memory, memoryQuery=request, memoryContext=pooled, memoryDelta=delta)
        first = hidden = F.layer_norm(h, (WIDTH,))
        for i, block in enumerate(self.blocks):
            if activity is None:
                h = h+.5*block(hidden)
            else:
                activity[f"narrow{i}"] = hidden
                activity[f"wide{i}"] = wide = block[1](block[0](hidden))
                h = h+.5*block[2](wide)
            hidden = F.layer_norm(h, (WIDTH,))
        # Reconsider the plan on both control decisions. Only current and
        # previous observations enter the controller, never the replay labels.
        logits = self.plan(hidden)
        likelihood = logits.sigmoid()
        combined = hidden + self.feedback(likelihood-.5)
        if activity is not None:
            activity.update(narrow4=hidden, plan=likelihood, combined=combined)
        hidden = combined
        raw = self.actor(hidden)
        pressed = 9*torch.tanh(raw[:, 10:13]/9)+self.prior >= 0
        axes = raw[:, :5]+self._offset(hidden, pressed)
        # Keep the auxiliary state-value regression out of the driving gradient.
        if activity is None:
            estimate = self.critic(hidden.detach())
        else:
            value = self.critic[1](self.critic[0](hidden.detach()))
            estimate = self.critic[2](value)
            activity.update(actor=raw, offsets=self.condition(hidden),
                            value=value, estimate=estimate)
        output = torch.cat((axes, raw[:, 5:], estimate), 1)
        if planning:
            return output, hidden, logits
        return (output, hidden, first) if inspect else (output, hidden)

    @torch.no_grad()
    def export(self):
        weights = {key: value.detach().float().cpu().numpy().copy()
                   for key, value in self.state_dict().items()}
        return dict(version=3 if self.memory_enabled else 2, name=self.name, weights=weights)
