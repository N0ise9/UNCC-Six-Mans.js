"""Learn which driving tactic to request from the controller during offline play."""
import json
import os
import random
import tempfile
from collections import Counter, deque
from dataclasses import dataclass, field
from math import cos, isfinite, sin
from pathlib import Path

from arena import Car, Frame, distance

HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Norm Practice"
MATCH = HOME / "matches.json"
TRAINING = HOME / "training.json"
PROMOTED = HOME / "validated.json"
ACTIONS = ("strike", "challenge", "control", "shadow", "cover", "support")
DISCOUNT = 0.91
HORIZON = 8  # about three seconds, with a bootstrap for longer plays


def arrival(car: Car, frame: Frame) -> float:
    """Approximate time to the ball, including turning and current closing speed."""
    gap = distance(car.pos, frame.ball)
    x = (frame.ball[0] - car.pos[0]) / max(1, gap)
    y = (frame.ball[1] - car.pos[1]) / max(1, gap)
    facing = x * cos(car.yaw) + y * sin(car.yaw)
    closing = x * car.vel[0] + y * car.vel[1]
    pace = min(2200, max(750, 1200 + 0.38 * closing + min(300, car.boost * 10)))
    return gap / pace + 0.32 * (1 - facing)


def options(f: Frame) -> tuple[str, tuple[str, ...]]:
    """A state in team coordinates and its legal tactics, default first."""
    me, d = f.me, f.me.direction
    teammates = [p for p in f.others if p.team == me.team and not p.demolished]
    mode = str(1 + sum(p.team == me.team for p in f.others))
    if f.kickoff:
        # At equal distances, the car on the attacking team's left goes.
        first = min([me, *teammates], key=lambda p: (round(distance(p.pos, f.ball)), -d * p.pos[0], p.id))
        return mode + "/kickoff", ("challenge",) if first.id == me.id else ("cover",)

    my_eta = arrival(me, f)
    rival_eta = min((arrival(p, f) for p in f.others if p.team != me.team and not p.demolished), default=10)
    ahead = sum(arrival(p, f) + 0.22 < my_eta for p in teammates)
    x, y, z = f.ball
    vx, vy, _ = f.velocity
    y *= d
    vy *= d
    goal_time = (y + 5120) / max(1, -vy)
    threat = (0 <= goal_time < 1.9 and abs(x + goal_time * vx) < 1100) or (y < -4000 and abs(x) < 1600)
    behind = me.pos[1] * d > y + 200
    pressure = rival_eta < my_eta + 0.32
    if threat:
        zone = "emergency"
        choices = ("challenge",) if my_eta < 1.2 and not ahead else ("cover",)
    elif ahead:
        zone = "rotate"
        choices = ("cover",) if ahead > 1 else (("cover", "support") if y < 0 else ("support", "cover"))
    elif behind:
        zone = "recover"
        choices = ("shadow", "cover") if y < 0 else ("shadow", "challenge")
    elif rival_eta + 0.38 < my_eta:
        zone = "second"
        choices = ("shadow", "challenge") if y > -2900 else ("cover", "challenge")
    elif pressure:
        zone = "contest"
        choices = ("challenge", "strike")
    else:
        zone = "space"
        choices = ("strike", "control", "challenge") if y > 1400 else ("control", "strike", "challenge")
    # Coarse bins pool equivalent plays on opposite teams without memorizing coordinates.
    flags = (y < -1500, y > 1500, abs(x) > 2300, z > 375, my_eta < 0.9, me.boost < 15, vy < -500)
    key = mode + "/" + zone + "/" + str(sum(int(value) << i for i, value in enumerate(flags)))
    return key, choices


def potential(f: Frame) -> float:
    """Reward moving the ball away from danger, with a small possession term."""
    d = f.me.direction
    field = (f.ball[1] + 0.45 * f.velocity[1]) * d / 5120
    ours = distance(f.me.pos, f.ball)
    theirs = min((distance(p.pos, f.ball) for p in f.others
                  if p.team != f.me.team and not p.demolished), default=ours)
    return 0.65 * max(-1, min(1, field)) + 0.12 * max(-1, min(1, (theirs - ours) / 1800))


@dataclass
class Model:
    # Each row is a running return estimate and number of completed updates.
    values: dict[str, tuple[float, int]] = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)

    @classmethod
    def load(cls, path: Path):
        try:
            data = json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            return cls()
        if data.get("version") != 1:
            raise ValueError(f"Unsupported practice model at {path}")
        values = {}
        for key, (q, n) in data["values"].items():
            if not isfinite(q) or abs(q) > 6 or type(n) is not int or n < 1:
                raise ValueError(f"Invalid practice model at {path}")
            values[key] = (q, n)
        return cls(values, Counter(data["counts"]))

    def save(self, path: Path):
        save_snapshot(path, {"version": 1, "counts": self.counts, "values": self.values})


def save_snapshot(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    temp = Path(file.name)
    try:
        with file:
            json.dump(payload, file, allow_nan=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class Policy:
    """On-policy n-step SARSA. Keep match updates separate from simulation."""

    def __init__(self, model: Model, *, prior: Model | None = None, explore=0.12, seed=None):
        self.model = model
        self.prior = prior or Model()
        self.rng = random.Random(seed)
        self.explore = explore
        self.history = deque()

    def value(self, key: str) -> float:
        # Real matches gradually supersede a capped number of simulation samples.
        q, n = self.model.values.get(key, (0, 0))
        base, samples = self.prior.values.get(key, (0, 0))
        if not samples:
            return n * q / (n + 3)
        # Start with exactly the value used in the head-to-head check.
        # Bound how long a simulation prior can outweigh actual games.
        weight = min(samples, 8) + 3
        return (n * q + weight * samples * base / (samples + 3)) / (n + weight)

    def choose(self, state: str, choices: tuple[str, ...], advice=None) -> str:
        self.used_advice = self.changed_choice = False
        if len(choices) > 1 and self.explore and self.rng.random() < self.explore:
            return self.rng.choice(choices)
        scores = {a: self.value(state + "/" + a) + (0.035 if a == choices[0] else 0) for a in choices}
        original = max(scores, key=scores.get)
        if advice and advice[0] in choices and advice[1] in choices:
            winner, other, bonus = advice
            # A replay preference only compares two available tactics. As the
            # car gains direct evidence it can outgrow this initial bias.
            n = sum(self.model.values.get(state + "/" + a, (0, 0))[1] for a in (winner, other))
            scores[winner] += bonus * 40 / (40 + n)
            self.used_advice = True
        choice = max(scores, key=scores.get)
        self.changed_choice = choice != original
        return choice

    def observe(self, key: str, reward: float, following: str | None):
        self.history.append((key, reward))
        tail = self.value(following) if following else 0.0
        while self.history and (following is None or len(self.history) >= HORIZON):
            target = tail
            for _, r in reversed(self.history):
                target = r + DISCOUNT * target
            item, _ = self.history.popleft()
            q, n = self.model.values.get(item, (0.0, 0))
            rate = max(0.055, 1 / (1 + n * 0.35))
            self.model.values[item] = (max(-6, min(6, q + rate * (target - q))), n + 1)
            self.model.counts["updates"] += 1

    def truncate(self, key: str):
        """A time-limited drill ending isn't a goal or a loss."""
        if self.history:
            last, reward = self.history.pop()
            # Bootstrap partial returns without making the cutoff a terminal result.
            self.observe(last, reward + DISCOUNT * self.value(key), None)
