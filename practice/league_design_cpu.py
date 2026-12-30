"""Torch-free, single-car inference for the league architecture trials.

Rows use the deployed direct observation format. Each car owns its own
six-tick history. The caller clears it on a discontinuity and advances it
only at 15 Hz. The 30 Hz refinement reads the same history.
"""
import numpy as np

from match_context import INTERCEPTS, SEAT_BLOCKS
from match_freedom import INPUTS, PRESSES
from match_policy import BASE_WIDTH
from neural_features import FIELD, V4_WIDTH, V5_WIDTH


NAMES = ("baseline", "residual", "attention", "motion", "gru", "joint")
ATTENTION = NAMES[2:]
TEMPORAL = NAMES[3:]
HISTORY = (6, 32)
HEADS, KEY = 4, 8
LATENT = HEADS*KEY
ROLES = np.array([0, 1, 1, -1, -1, -1], dtype=np.float32)
BITS = np.array([1, 2, 4], dtype=np.int64)


def _slots():
    """Keep each car's pose, race, pressure and tendency fields together.

    Seats in the controller's flat observation are ordered by intercept
    time, so their ordering can change between consecutive observations.
    Represent each exactly once, with the same weights for every car.
    """
    context = BASE_WIDTH
    drop = V5_WIDTH - V4_WIDTH
    blocks = [(32, 13), (125, 10)]
    for offset, width in SEAT_BLOCKS:
        start = context+offset-(drop if offset >= V5_WIDTH else 0)
        blocks.append((start, width))
    cars = [[start+i*width+j for start, width in blocks for j in range(width)]
            for i in range(5)]
    # The ball competes with cars for attention and remains visible in
    # global context, including when an opponent is the focus of a head.
    field = context+FIELD.start-drop
    hits = context+INTERCEPTS-drop
    ball = [*range(context+9, context+19), *range(field+137, hits),
            *range(hits+48, hits+63), *range(119, 125), *range(context+189, context+193)]
    entities = np.asarray([ball, *cars], dtype=np.int64)
    global_indices = np.setdiff1d(np.arange(INPUTS), entities[1:].ravel())
    if entities.shape != (6, 63) or len(global_indices) != INPUTS-315:
        raise RuntimeError("Incompatible league entity layout")
    return entities, global_indices


ENTITIES, GLOBAL = _slots()
# Locations of the two per-car flags in each token, after race and cues.
DEMO, PRESENT = 13+10+17, 13+10+18
# Current movement from the decision and the detailed car pose. Include
# pitch and roll rates in the local frame, then a validity flag at 31.
MOTION = np.array([*range(13), *range(14, 21), *range(BASE_WIDTH+25, BASE_WIDTH+34),
                   BASE_WIDTH+156, BASE_WIDTH+157], dtype=np.int64)


def motion(x):
    """Store physical evidence, never a prior prediction or future control."""
    if x.shape != (INPUTS,):
        raise ValueError("Invalid driver observation")
    row = np.empty(32, np.float32)
    row[:31] = x[MOTION]
    row[31] = 1.
    return row


def _shapes(name):
    width = 96 if name == "baseline" else 128
    attention = name in ATTENTION
    shapes = {}

    def linear(key, size, out):
        shapes[key+".weight"] = (out, size)
        shapes[key+".bias"] = (out,)

    linear("input", len(GLOBAL) if attention else INPUTS, width)
    if attention:
        linear("entity", 64, 2*LATENT)
        linear("query", width, LATENT)
        linear("pool", LATENT, width)
    if name == "gru":
        shapes["memory.weight_ih_l0"] = (3*64, 32)
        shapes["memory.weight_hh_l0"] = (3*64, 64)
        linear("trace", 64, width)
    elif name in TEMPORAL:
        linear("trace", HISTORY[0]*HISTORY[1], width)
    linear("hidden", width, width)
    if name != "baseline":
        linear("residual", width, width)
    linear("actor", width, 13)
    if name == "joint":
        linear("condition", width, 8*5)
    linear("critic.0", width, 64)
    linear("critic.2", 64, 1)
    return shapes


def _normalize(x):
    return (x-x.mean())/np.sqrt(x.var()+np.float32(1e-5))


def _sigmoid(x):
    # (tanh(x/2)+1)/2 is stable at either end of the float32 range.
    return .5+.5*np.tanh(.5*x)


class Policy:
    """An immutable design packet can be reused across cars and matches."""

    def __init__(self, packet):
        if (not isinstance(packet, dict) or packet.get("version") != 1
                or packet.get("name") not in NAMES or not isinstance(packet.get("weights"), dict)):
            raise ValueError("Unknown league architecture")
        self.name = packet["name"]
        shapes = _shapes(self.name)
        self.width = shapes["hidden.bias"][0]
        weights = packet["weights"]
        if set(weights) != set(shapes):
            raise ValueError("Incomplete league architecture")
        self.w = {}
        for k, shape in shapes.items():
            a = weights[k]
            if (not isinstance(a, np.ndarray) or a.dtype != np.float32
                    or a.shape != shape or not np.isfinite(a).all()):
                raise ValueError("Invalid league weights for "+k)
            self.w[k] = a.copy()
            self.w[k].flags.writeable = False

    def _linear(self, key, x):
        return x @ self.w[key+".weight"].T + self.w[key+".bias"]

    def _attention(self, x, h):
        tokens = np.empty((6, 64), np.float32)
        tokens[:, :63] = x[ENTITIES]
        tokens[:, 63] = ROLES
        valid = (tokens[:, PRESENT] > .5) & (tokens[:, DEMO] < .5)
        valid[0] = True
        key, value = np.tanh(self._linear("entity", tokens)).reshape(6, 2, HEADS, KEY).transpose(1, 0, 2, 3)
        query = self._linear("query", h).reshape(HEADS, KEY)
        scores = (key*query).sum(-1)*np.float32(KEY**-.5)
        scores[~valid] = -np.inf
        weights = np.exp(scores-scores.max(0))
        weights /= weights.sum(0)
        return self._linear("pool", (value*weights[..., None]).sum(0).ravel())

    def _temporal(self, x, history):
        prev = history[:, 31:32]
        changes = np.empty(HISTORY, np.float32)
        changes[:, :31] = (x[MOTION]-history[:, :31])*prev
        changes[:, 31:] = prev
        if self.name != "gru":
            return self._linear("trace", changes.ravel())
        # PyTorch's GRU uses reset, update, new order, reset after the
        # hidden projection. Zero bias keeps leading padding neutral.
        g = np.zeros(64, np.float32)
        gates = changes @ self.w["memory.weight_ih_l0"].T
        for a in gates:
            b = self.w["memory.weight_hh_l0"] @ g
            reset, update = _sigmoid(a[:128]+b[:128]).reshape(2, 64)
            new = np.tanh(a[128:]+reset*b[128:])
            g = new+update*(g-new)
        return self._linear("trace", g)

    def trace(self, x, history):
        """Expose the two hidden representations for live diagnostics."""
        if (x.shape != (INPUTS,) or x.dtype != np.float32 or history.shape != HISTORY
                or history.dtype != np.float32):
            raise ValueError("Expected a float32 observation and six motion samples")
        h = self._linear("input", x[GLOBAL] if self.name in ATTENTION else x)
        if self.name == "baseline":
            first = np.tanh(h)
            h = np.tanh(self._linear("hidden", first))
        else:
            if self.name in ATTENTION:
                h += self._attention(x, h)
            if self.name in TEMPORAL:
                h += self._temporal(x, history)
            first = _normalize(h)
            r = self._linear("hidden", first)
            h = _normalize(h+self._linear("residual", r*_sigmoid(r)))
        out = np.empty(14, np.float32)
        out[:13] = self._linear("actor", h)
        if self.name == "joint":
            pressed = 9*np.tanh(out[10:13]/9)+PRESSES >= 0
            combo = int(pressed @ BITS)
            offset = slice(combo*5, combo*5+5)
            out[:5] += self.w["condition.weight"][offset] @ h + self.w["condition.bias"][offset]
        out[13:] = self._linear("critic.2", np.tanh(self._linear("critic.0", h)))
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite driver output")
        return first, h, out

    def __call__(self, x, history):
        return self.trace(x, history)[2]
