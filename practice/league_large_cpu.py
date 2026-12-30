"""Torch-free inference for a single large, frozen league controller."""
import numpy as np

from league_design_cpu import BITS, DEMO, ENTITIES, GLOBAL, MOTION, PRESENT, ROLES
from match_freedom import INPUTS, PRESSES
from match_policy import BASE_WIDTH
from neural_features import FIELD, V4_WIDTH, V5_WIDTH
from neural_field import PAD_COUNT

NAME = "large"
WIDTH, EXPAND, DEPTH = 512, 1024, 4
HEADS, KEY = 4, 16
LATENT = HEADS*KEY
HISTORY = (32, 32)
MEMORY_ROWS = 4
EXTENDED_HISTORY = (HISTORY[0]+MEMORY_ROWS, HISTORY[1])
# The observation compresses the Academy objective out of the field context.
# Each canonical pad has x, y, signed size (zero when absent), cooldown/10.
PAD_START = BASE_WIDTH + FIELD.start - (V5_WIDTH - V4_WIDTH) + 1
PAD_STOP = PAD_START + PAD_COUNT*4
CONTEXT = GLOBAL[(GLOBAL < PAD_START) | (GLOBAL >= PAD_STOP)]
# Convert normalized car coordinates to the canonical pad coordinates.
SCALE = np.array([4100./4096., 5200./5120.], dtype=np.float32)
LAGS = np.arange(HISTORY[0], 0, -1, dtype=np.float32) / HISTORY[0]


def _shapes():
    sizes = dict(input=(len(CONTEXT), WIDTH), query=(WIDTH, 3*LATENT), pool=(3*LATENT, WIDTH),
                 entities=(64, 2*LATENT), pads=(16, 2*LATENT), temporal=(64, 2*LATENT),
                 actor=(WIDTH, 13), condition=(WIDTH, 40))
    sizes["critic.0"] = WIDTH, 128
    sizes["critic.2"] = 128, 1
    for i in range(DEPTH):
        sizes[f"blocks.{i}.0"] = WIDTH, EXPAND
        sizes[f"blocks.{i}.2"] = EXPAND, WIDTH
    shapes = {"position": (HISTORY[0], 2*LATENT)}
    for name, (a, b) in sizes.items():
        shapes[name+".weight"] = (b, a)
        shapes[name+".bias"] = (b,)
    return shapes


def _norm(x):
    centered = x-x.mean()
    return centered / np.sqrt((centered*centered).mean()+np.float32(1e-5))


def _pad_tokens(x):
    raw = x[PAD_START:PAD_STOP].reshape(PAD_COUNT, 4)
    mask = np.abs(raw[:, 2]) > .5
    me = x[:2]*SCALE
    delta = raw[:, :2]-me
    forward = x[6:8]
    across = delta[:, 1]*forward[0]-delta[:, 0]*forward[1]
    ball = me+x[15:17]*(2*SCALE)
    intercept = x[22:24]*SCALE
    tokens = np.empty((PAD_COUNT, 16), np.float32)
    tokens[:, :4] = raw
    tokens[:, 4] = raw[:, 3] <= 0.
    tokens[:, 5:7] = delta
    tokens[:, 7:9] = raw[:, :2]-ball
    tokens[:, 9:11] = raw[:, :2]-intercept
    tokens[:, 11] = (delta*delta).sum(-1)
    tokens[:, 12] = delta @ forward
    tokens[:, 13] = across
    tokens[:, 14] = delta @ x[3:5]
    tokens[:, 15] = (1.-x[10])*(raw[:, 2] > 0.)
    return tokens, mask


def _timeline(x, history):
    # Oldest to newest. Invalid prefixes never contribute to a later
    # difference, even when the caller reused stale history storage.
    valid = history[:, 31] > .5
    past = history[:, :31]
    tokens = np.empty((HISTORY[0], 64), np.float32)
    tokens[:, :31] = x[MOTION]-past
    tokens[0, 31:62] = 0.
    tokens[1:, 31:62] = (past[1:]-past[:-1])*valid[:-1, None]
    tokens[:, 62] = LAGS
    tokens[:, 63] = valid
    return tokens, valid


class Policy:
    """Read-only NumPy arrays. Motion histories belong to individual seats."""

    name = NAME
    width = WIDTH
    history_shape = HISTORY

    def __init__(self, packet):
        if (not isinstance(packet, dict) or type(packet.get("version")) is not int
                or packet["version"] not in (1, 2, 3) or packet.get("name") != NAME
                or not isinstance(packet.get("weights"), dict)):
            raise ValueError("Unknown large league controller format")
        weights, shapes = packet["weights"], _shapes()
        self.planning = packet["version"] >= 2
        if self.planning:
            shapes.update({"plan.weight": (48, WIDTH), "plan.bias": (48,),
                           "feedback.weight": (WIDTH, 48)})
        self.memory_enabled = packet["version"] == 3
        if self.memory_enabled:
            self.history_shape = EXTENDED_HISTORY
            shapes.update({"memory_query.weight": (LATENT, WIDTH), "memory_query.bias": (LATENT,),
                           "memory.weight": (2*LATENT, HISTORY[1]), "memory.bias": (2*LATENT,),
                           "memory_position.weight": (MEMORY_ROWS, 2*LATENT),
                           "memory_pool.weight": (WIDTH, LATENT)})
        if set(weights) != set(shapes):
            raise ValueError("Inconsistent large league controller layers")
        self.w = {}
        for key, shape in shapes.items():
            a = weights[key]
            if (not isinstance(a, np.ndarray) or a.dtype != np.float32
                    or a.shape != shape or not np.isfinite(a).all()):
                raise ValueError("Invalid large league parameter "+key)
            self.w[key] = a.copy()
            self.w[key].flags.writeable = False

    def _linear(self, name, x):
        return x @ self.w[name+".weight"].T + self.w[name+".bias"]

    def _attention(self, name, query, tokens, valid, record=None):
        content = self._linear(name, tokens)
        if name == "temporal":
            content += self.w["position"]
        elif name == "memory":
            content += self.w["memory_position.weight"]
        key, value = np.tanh(content).reshape(len(tokens), 2, HEADS, KEY).transpose(1, 0, 2, 3)
        scores = (key*query).sum(-1)*np.float32(KEY**-.5)
        scores[~valid] = -1e4
        weights = np.exp(scores-scores.max(0))
        weights /= weights.sum(0)
        weights[~valid] = 0.
        if record is not None:
            record.append((weights, key, value))
        return (weights[..., None]*value).sum(0).ravel()

    def trace(self, x, history, *, activity=None):
        if (not isinstance(x, np.ndarray) or x.shape != (INPUTS,) or x.dtype != np.float32
                or not isinstance(history, np.ndarray) or history.shape not in (HISTORY, self.history_shape)
                or history.dtype != np.float32 or not np.isfinite(x).all() or not np.isfinite(history).all()):
            raise ValueError("Expected a finite observation and compatible motion history")
        short = history[:HISTORY[0]]
        h = self._linear("input", x[CONTEXT])
        projection = _norm(h)
        query = self._linear("query", projection).reshape(3, HEADS, KEY)
        entities = np.empty((6, 64), np.float32)
        entities[:, :63] = x[ENTITIES]
        entities[:, 63] = ROLES
        visible = (entities[:, PRESENT] > .5) & (entities[:, DEMO] < .5)
        visible[0] = True
        record = [] if activity is not None else None
        context = np.concatenate((self._attention("entities", query[0], entities, visible, record),
                                  self._attention("pads", query[1], *_pad_tokens(x), record),
                                  self._attention("temporal", query[2], *_timeline(x, short), record)))
        if activity is not None:
            activity.update(pools=record, history=short, projection=h, queries=query, context=context)
        h = h+self._linear("pool", context)
        if self.memory_enabled and history.shape == EXTENDED_HISTORY:
            memory = history[HISTORY[0]:]
            valid = memory[:, -1] > 0.
            memory = np.where(valid[:, None], memory, np.float32(0.))
            request = self._linear("memory_query", projection).reshape(HEADS, KEY)
            pooled = self._attention("memory", request, memory, valid, record)
            delta = self.w["memory_pool.weight"] @ pooled
            h = h+delta
            if activity is not None:
                activity.update(memory=memory, memoryQuery=request, memoryContext=pooled, memoryDelta=delta)
        first = hidden = _norm(h)
        for i in range(DEPTH):
            r = self._linear(f"blocks.{i}.0", hidden)
            wide = r*(.5+.5*np.tanh(.5*r))
            if activity is not None:
                activity[f"narrow{i}"] = hidden
                activity[f"wide{i}"] = wide
            h = h+.5*self._linear(f"blocks.{i}.2", wide)
            hidden = _norm(h)
        if activity is not None:
            activity["narrow4"] = hidden
        if self.planning:
            logits = self._linear("plan", hidden)
            plan = 1./(1.+np.exp(-np.clip(logits, -80., 80.)))
            hidden = hidden + self.w["feedback.weight"] @ (plan-.5)
            if activity is not None:
                activity.update(plan=plan, combined=hidden)
        out = np.empty(14, np.float32)
        out[:13] = self._linear("actor", hidden)
        if activity is not None:
            activity.update(actor=out[:13].copy(), offsets=self._linear("condition", hidden))
        pressed = 9*np.tanh(out[10:13]/9)+PRESSES >= 0
        start = 5*int(pressed @ BITS)
        s = slice(start, start+5)
        out[:5] += self.w["condition.weight"][s] @ hidden + self.w["condition.bias"][s]
        value = np.tanh(self._linear("critic.0", hidden))
        out[13:] = self._linear("critic.2", value)
        if activity is not None:
            activity.update(value=value, estimate=out[13:])
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite large league controller output")
        return first, hidden, out

    def __call__(self, x, history):
        return self.trace(x, history)[2]
