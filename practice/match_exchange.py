"""Share verified outcomes, never PPO samples or held-out results, between drivers."""
from dataclasses import dataclass
import numpy as np

from arena import Controls
from match_choices import choices
from match_demonstrations import Demonstrations
from match_forecast import forecast
from match_rehearsal import Capture

# Pressure and refills are useful but less decisive than a verified shot or save.
QUALITY = {"shot": 1.35, "save": 1.4, "pass": 1.15, "control": .9, "boost": .7, "pressure": .6}


@dataclass(frozen=True)
class Exercise:
    start: object
    source: str
    rival: str
    weights: object = None
    bootstrap: bool = False
    monitor: bool = False
    teacher: bool = False


def values(cmd):
    return cmd.throttle, cmd.steer, cmd.pitch, cmd.yaw, cmd.roll, cmd.jump, cmd.boost, cmd.handbrake


def _different(a, b):
    x, y = values(a), values(b)
    return x[5:] != y[5:] or max(abs(p-q) for p, q in zip(x[:5], y[:5])) > .12


class Exchange:
    """Bounded to a single short training game. No raw frames enter a checkpoint."""
    def __init__(self, side, shadow):
        self.side, self.shadow = side, shadow
        self.learner = Demonstrations(side)
        self.rival = Demonstrations(1-side) if shadow is not None else None
        self.recent = Capture(side)
        self.failures = []
        self.prior, self.guidance, self.original = {}, {}, {}
        self.scratch = None

    def observe(self, sim, frames, tick, fresh, proposals):
        # Record what the *protected* controller would have done before
        # observing the opponent's command or the outcome of the play.
        if fresh:
            self.recent.history.clear()
            self.prior.clear()
        self.recent.observe(sim, frames, tick)
        for f, command in zip(frames[self.side::2], proposals):
            self.original[id(f)] = command
        if self.shadow is not None:
            rivals = frames[1-self.side::2]
            predicted = self.shadow(rivals, fresh)
            self.scratch = [None]*len(frames)
            # Store the same pre-action trajectory the learner sees. Keep
            # the reference driver and the tactical examples unchanged.
            self.observed = list(frames)
            self.observed[1-self.side::2] = map(forecast, rivals)
            for f, action, seat in zip(self.observed[1-self.side::2], predicted, self.shadow.seats):
                self.guidance[id(f)] = (*self.prior.get(f.me.id, (Controls(), None)), action)
                self.prior[f.me.id] = (Controls(), seat.key)

    def refine(self, frames):
        if self.shadow is not None:
            self.shadow.correct(frames, 1-self.side, self.scratch)

    def step(self, tick, frames, after, issued, missed, executed=None):
        self.learner.step(tick, frames, after, issued, executed)
        if self.rival is not None:
            self.rival.step(tick, self.observed, after, issued, executed)
            for i in range(1-self.side, len(frames), 2):
                car = frames[i].me
                if car.demolished or after[i].me.demolished:
                    self.prior.pop(car.id, None)
                else:
                    self.prior[car.id] = (issued if executed is None else executed)[i], self.prior[car.id][1]
        if missed:
            for when, scene in reversed(self.recent.history):
                if 18 <= tick-when <= 33:
                    self.failures.append(scene)
                    self.recent.history.clear()
                    break

    def finish(self):
        discoveries = []
        for example in self.learner.finish():
            f, _, kind, _, action, *_ = example
            # Don't copy random steering noise into the tactical coach.
            # Transfer only the inferred tactic from an independently
            # confirmed successful action that differs from the proposal.
            if kind in ("shot", "save", "pass", "control", "boost") and _different(action, self.original[id(f)]):
                discoveries.append(example)
        lessons = []
        if self.rival is not None:
            for example in sorted(self.rival.finish(), key=lambda e: -QUALITY[e[2]]):
                f, _, kind, context, command, role, last, _ = example
                previous, key, reference = self.guidance[id(f)]
                obs, _, _ = choices(f, context=context, previous=key, last=last, assignment=role)
                # The label, skill and outcome are never part of the input.
                tail = (*values(previous), bool(f.flip_available), *values(reference))
                x = np.concatenate((obs.state, np.asarray(tail, np.float32)))
                if np.isfinite(x).all() and np.isfinite(values(command)).all():
                    lessons.append((x, command, QUALITY[kind]))
        return dict(lessons=lessons[:24], discoveries=discoveries[:12], mistakes=self.failures[-2:])
