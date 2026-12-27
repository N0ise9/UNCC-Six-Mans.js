"""Learn which driving tactic to request from the controller during offline play."""
import json
import os
import random
import tempfile
from collections import Counter, deque
from dataclasses import dataclass, field
from math import cos, isfinite, sin
from pathlib import Path
from time import sleep

from arena import Car, Frame, distance
from neural_kickoff import kickoff_role
from skills import validate as validate_skills

# Keep temporary checkpoints and their atomic replacements on the physical
# volume, including when the user relocates practice with a directory junction.
LOCAL = Path(os.environ.get("LOCALAPPDATA", Path.home()))
HOME = (LOCAL / "Norm Practice").resolve()
MATCH = HOME / "matches.json"
TRAINING = HOME / "training.json"
PROMOTED = HOME / "validated.json"
ACTIONS = ("strike", "challenge", "control", "shadow", "cover", "support")
DISCOUNT = 0.91
HORIZON = 8  # about three seconds, with a bootstrap for longer plays


def arrival(car: Car, frame: Frame, closure=0) -> float:
    """Approximate time to the ball, including turning and current closing speed."""
    gap = distance(car.pos, frame.ball)
    x = (frame.ball[0] - car.pos[0]) / max(1, gap)
    y = (frame.ball[1] - car.pos[1]) / max(1, gap)
    facing = x * cos(car.yaw) + y * sin(car.yaw)
    closing = x * car.vel[0] + y * car.vel[1]
    pace = min(2200, max(750, 1200 + 0.38 * closing + min(300, car.boost * 10)))
    return gap / pace + 0.32 * (1 - facing) - closure / max(1200, pace)


def options(f: Frame, closure=None) -> tuple[str, tuple[str, ...]]:
    """A state in team coordinates and its legal tactics, default first."""
    me, d = f.me, f.me.direction
    teammates = [p for p in f.others if p.team == me.team and not p.demolished]
    mode = str(1 + sum(p.team == me.team for p in f.others))
    if f.kickoff:
        return mode + "/kickoff", ("challenge",) if kickoff_role(f) == 0 else ("cover",)

    my_eta = arrival(me, f)
    closure = closure or {}
    rival_eta = min((arrival(p, f, closure.get(p.id, 0)) for p in f.others
                     if p.team != me.team and not p.demolished), default=10)
    ahead = sum(arrival(p, f, closure.get(p.id, 0)) + 0.22 < my_eta for p in teammates)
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
    by_mode: dict[str, Counter] = field(default_factory=dict)
    revision: str = "legacy"
    skills: dict[str, list[int]] = field(default_factory=dict)
    tuning: dict[str, dict[str, int]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path):
        try:
            data = json.loads(path.read_text("utf-8"))
        except FileNotFoundError:
            return cls()
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("values"), dict):
            raise ValueError(f"Unsupported practice model at {path}")
        def counters(row):
            if not isinstance(row, dict) or any(type(n) is not int or n < 0 for n in row.values()):
                raise ValueError(f"Invalid practice counts at {path}")
            return Counter(row)

        counts = counters(data["counts"])
        modes = data.get("by_mode", {})
        revision = data.get("revision", "legacy")
        if (not isinstance(modes, dict) or modes.keys() - {"1", "2", "3"} or
                not isinstance(revision, str) or (revision != "legacy" and
                (len(revision) != 32 or any(c not in "0123456789abcdef" for c in revision)))):
            raise ValueError(f"Invalid practice metadata at {path}")
        by_mode = {size: counters(row) for size, row in modes.items()}
        if by_mode and sum(by_mode.values(), Counter()) != counts:
            raise ValueError(f"Inconsistent practice counts at {path}")
        values = {}
        for key, (q, n) in data["values"].items():
            if type(q) not in (float, int) or not isfinite(q) or abs(q) > 6 or type(n) is not int or n < 1:
                raise ValueError(f"Invalid practice model at {path}")
            values[key] = (q, n)
        skills, tuning = data.get("skills", {}), data.get("tuning", {})
        validate_skills(skills, tuning)
        return cls(values, counts, by_mode, revision, skills, tuning)

    def save(self, path: Path):
        data = {"version": 1, "counts": self.counts, "values": self.values}
        if self.by_mode:
            data.update(by_mode=self.by_mode, revision=self.revision)
        if self.skills:
            data["skills"] = self.skills
        if self.tuning:
            data["tuning"] = self.tuning
        save_snapshot(path, data)

    def simulation_modes(self):
        """Recover independent simulator checkpoints, including the original solo-only format."""
        modes = self.by_mode or {"1": self.counts}
        totals = Counter()
        for key, (_, n) in self.values.items():
            size, sep, _ = key.partition("/")
            if size not in modes or not sep or key.rsplit("/", 1)[-1] not in ACTIONS:
                raise ValueError("Unexpected situation in simulation checkpoint")
            totals[size] += n
        if any(totals[size] != counts["updates"] for size, counts in modes.items()):
            raise ValueError("Incomplete simulation checkpoint")
        return modes


def publish_checkpoint(temp: Path, path: Path):
    """Keep the last complete file in place while a Windows reader closes it."""
    # A reader inspecting a model can keep a handle open across multiple
    # scheduler slices. Back off for about eight seconds, keeping the
    # flushed candidate intact and the old file readable throughout.
    for attempt in range(40):
        try:
            os.replace(temp, path)
            return
        except PermissionError as error:
            if attempt == 39 or getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            sleep(min(.25, .002 * 2**attempt))


def save_snapshot(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    temp = Path(file.name)
    try:
        with file:
            json.dump(payload, file, allow_nan=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        publish_checkpoint(temp, path)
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

    def value(self, key: str, *, simulation=True) -> float:
        # Real matches gradually supersede a capped number of simulation samples.
        q, n = self.model.values.get(key, (0, 0))
        base, samples = self.prior.values.get(key, (0, 0)) if simulation else (0, 0)
        if not samples:
            return n * q / (n + 3)
        # Start with exactly the value used in the head-to-head check.
        # Bound how long a simulation prior can outweigh actual games.
        weight = min(samples, 8) + 3
        return (n * q + weight * samples * base / (samples + 3)) / (n + weight)

    def choose(self, state: str, choices: tuple[str, ...], advice=None) -> str:
        self.used_advice = self.changed_choice = False
        self.used_simulation = self.simulation_changed = False
        if len(choices) > 1 and self.explore and self.rng.random() < self.explore:
            return self.rng.choice(choices)
        bonuses = dict.fromkeys(choices, 0.0)
        bonuses[choices[0]] = 0.035

        def best(simulation=True):
            return max(choices, key=lambda a: self.value(state + "/" + a, simulation=simulation) + bonuses[a])

        original = best()
        if advice and advice[0] in choices and advice[1] in choices:
            winner, other, bonus = advice
            # A replay preference only compares two available tactics. As the
            # car gains direct evidence it can outgrow this initial bias.
            n = sum(self.model.values.get(state + "/" + a, (0, 0))[1] for a in (winner, other))
            bonuses[winner] += bonus * 40 / (40 + n)
            self.used_advice = True
        choice = best() if self.used_advice else original
        self.changed_choice = choice != original
        if self.prior.values and len(choices) > 1 and any(state + "/" + a in self.prior.values for a in choices):
            # Keep the same live experience, forecast, replay preference and
            # tie order. Only remove simulation evidence for this comparison.
            self.used_simulation = True
            self.simulation_changed = choice != best(simulation=False)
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
