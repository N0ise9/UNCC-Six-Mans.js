"""Bounded teaching set from successful actions in full-speed practice games."""
from math import dist, hypot

import numpy as np
import torch

import match_attack
from match_choices import choices
from match_execution import PACE, STEER
from match_plans import PLAN_WIDTH
from match_policy import INDEX, WIDTH, N
from match_rotation import SIGNALS
from match_routes import ROUTE_WIDTH


CAPACITY = 4096
KINDS = ("pressure", "control", "shot", "pass", "boost", "save")
LANES = slice(WIDTH+SIGNALS, WIDTH+SIGNALS+PLAN_WIDTH)
INPUTS = LANES.stop+ROUTE_WIDTH
PRIOR = slice(INPUTS, INPUTS+N)
# Compact checkpoint rows include tactical labels and optional ground residuals.
LABEL, KIND, MODE, PEDAL, TURN, USE_PEDAL, USE_TURN, SIZE = range(PRIOR.stop, PRIOR.stop+8)


def _corrections(row, motor, f, key, context, assignment, decision, action):
    """Fit only controls that Norm can refine from the same uncorrected motor."""
    if (motor is None or not f.me.grounded or f.me.pos[2] > 50 or action.jump or
            action.handbrake or assignment and assignment.rank):
        return
    dest = decision.target(key)
    initiative = match_attack.initiative(f)
    target = match_attack.route(f, key, dest) if initiative else None
    motor.reset()
    base = motor.act(f, key, target=target, observed=context, destination=dest,
                     attack=initiative, routing=True, precise=True, possession=True)
    if base.jump or base.handbrake:
        return
    # The residual is bounded by tanh(tanh(logit)). A sharp disagreement
    # over turn direction is a tactical disagreement, not a fine adjustment.
    near = hypot(f.ball[0]-f.me.pos[0], f.ball[1]-f.me.pos[1]) < 550.
    for j, diff in enumerate(((action.throttle-base.throttle)/(1.25 if near else .52),
                              (action.steer-base.steer)/.16)):
        if abs(diff) <= .75:
            row[PEDAL+j], row[USE_PEDAL+j] = diff, 1.


def encode(example, motor):
    frame, key, kind, context, action, assignment, last, pad = example
    if frame.kickoff or frame.me.demolished or key not in INDEX or kind not in KINDS:
        return None
    obs, decision, _ = choices(frame, context=context, last=last, assignment=assignment)
    label = INDEX[key]
    if obs.bias[label] <= -100. or np.count_nonzero(obs.bias > -100.) <= 1:
        return None
    if kind == "boost":
        destination = decision.target(key)
        if not pad or not destination or dist(pad, destination[:2]) > 20.:
            return None
    row = np.zeros(SIZE, np.float32)
    row[:INPUTS] = obs.state
    row[PRIOR] = obs.bias
    row[LABEL:PEDAL] = label, KINDS.index(kind), (len(frame.others)+1)//2
    _corrections(row, motor, frame, key, context, assignment, decision, action)
    if np.isfinite(row).all() and np.abs(row).max() < 65504:
        return row


class Coaching:
    """One ring shared by all seats. Save numeric features, never raw games."""
    def __init__(self, generation, state=None):
        self.started = generation
        self.games = self.accepted = self.used = self.batch_size = 0
        self.kinds = dict.fromkeys(KINDS, 0)
        self.rows = np.empty((CAPACITY, SIZE), np.float16)
        if state is not None:
            meta = state["metrics"]
            self.started = meta["startedAt"]
            self.games, self.accepted, self.used = meta["games"], meta["accepted"], meta["used"]
            self.batch_size = meta["batch"]
            self.kinds = dict(meta["kinds"])
            saved = state["rows"].numpy()
            if (saved.shape != (self.count, SIZE) or saved.dtype != np.float16 or
                    not np.isfinite(saved).all() or set(self.kinds) != set(KINDS)
                    or self.accepted != sum(self.kinds.values()) or self.started > generation
                    or (saved[:, LABEL] < 0).any() or (saved[:, LABEL] >= N).any()):
                raise ValueError("Inconsistent sparring examples")
            self.rows[:self.count] = saved

    @property
    def count(self):
        return min(self.accepted, CAPACITY)

    def metrics(self):
        return dict(startedAt=self.started, games=self.games, accepted=self.accepted,
                    used=self.used, buffered=self.count, capacity=CAPACITY, batch=self.batch_size,
                    kinds=dict(self.kinds))

    def state(self):
        return dict(metrics=self.metrics(), rows=torch.from_numpy(self.rows[:self.count]))

    def collect(self, examples, motor):
        self.games += 1
        for example in examples:
            row = encode(example, motor)
            if row is not None:
                self.rows[self.accepted % CAPACITY] = row
                self.accepted += 1
                self.kinds[example[2]] += 1

    def sample(self, generation):
        # Avoid repeating tiny batches while the first games accumulate.
        # Temper the sampling imbalance between common and rare outcomes.
        self.batch_size = min(64, self.count//4)
        if not self.batch_size:
            return None
        rows = self.rows[:self.count]
        kind = rows[:, KIND].astype(int)
        mode = rows[:, MODE].astype(int)
        probability = 1./np.sqrt(np.bincount(kind)[kind]*np.bincount(mode)[mode])
        indices = np.random.default_rng(generation).choice(
            self.count, self.batch_size, replace=False, p=probability/probability.sum())
        self.used += self.batch_size
        return rows[indices].astype(np.float32)


def demonstration_loss(model, rows):
    """Supervise available tactics and realizable motor corrections only."""
    ids = rows[:, LABEL].long()
    scores, means = model(rows[:, :INPUTS], ids, rows[:, LANES])
    policy = torch.nn.functional.cross_entropy(scores[:, :N]+rows[:, PRIOR], ids)
    controls = means[:, [PACE, STEER]].tanh()
    mask = rows[:, USE_PEDAL:SIZE]
    error = (controls-rows[:, PEDAL:USE_PEDAL]).square()*mask
    return policy + .35*error.sum()/mask.sum().clamp_min(1.)
