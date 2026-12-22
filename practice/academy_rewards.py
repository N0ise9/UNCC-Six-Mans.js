"""Bounded outcome rewards for paired Academy practice. Never award exam credit."""
from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class Rewards:
    slope: float
    components: dict[str, np.ndarray]

    @property
    def total(self):
        return sum(self.components.values())

    def summary(self):
        return dict(mean=float(self.total.mean()), slope=self.slope,
                    **{key: float(values.mean()) for key, values in self.components.items()})


def rewards(completed, error, speed, efficiency, stability, *, radius, slope):
    """Measure each attempt once. All quality inputs except error are in [0, 1]."""
    completed = np.asarray(completed)
    if (completed.dtype != np.bool_ or completed.ndim != 1 or not len(completed)
            or not isfinite(radius) or radius <= 0 or not 1 <= slope <= 2):
        raise ValueError("Invalid practice outcomes or precision scale")
    error, speed, efficiency, stability = (
        np.asarray(x, dtype=np.float64) for x in (error, speed, efficiency, stability))
    for values, maximum in ((error, np.inf), (speed, 1.), (efficiency, 1.), (stability, 1.)):
        if (values.shape != completed.shape or not np.isfinite(values).all()
                or np.any(values < 0) or np.any(values > maximum)):
            raise ValueError("Invalid reward measurement")
    if np.any(completed & (error > radius)):
        raise ValueError("Completion outside the current error tolerance")
    # A failed attempt can show progress without earning completion, speed
    # or hold points. Even a perfectly centered failure earns at most 0.10.
    quality = np.where(completed, 1., .25)
    return Rewards(slope, dict(
        completion=.40 * completed,
        precision=.30 * quality * np.exp(-slope * (error / radius)),
        speed=.15 * completed * speed,
        efficiency=.10 * quality * efficiency,
        stability=.05 * completed * stability,
    ))


def driving_rewards(skill, state, run):
    """Speed is the fraction of this start's time budget saved by the driver."""
    if run["radius"] != state["practiceRadius"]:
        raise ValueError("Practice tolerances changed before scoring")
    remaining = 1 - run["elapsed"] / run["deadlines"]
    return skill.rewards(state, completed=np.isfinite(run["durations"]), error=run["errors"],
                         speed=remaining, efficiency=run["efficiency"], stability=run["stability"])


def preferred_actions(first, second, advantage):
    """Learn only from the successful winner of each matched pair.

    Divide the absolute reward improvement over the winner's active decisions.
    Long detours and repeated frames of a stationary hold earn no extra votes.
    """
    count = first["total"]
    if (second["total"] != count or advantage.shape != (count,) or not np.isfinite(advantage).all()
            or not np.array_equal(first["states"][:count], second["states"][:count])
            or not np.array_equal(first["deadlines"], second["deadlines"])):
        raise ValueError("Expected paired practice on identical starts and deadlines")
    rows = []
    for run, gain in ((first, -advantage), (second, advantage)):
        ids = run["owners"]
        eligible = (gain > 0) & np.isfinite(run["durations"])
        mask = eligible[ids] & ~run["holding"]
        if not mask.any():
            continue
        selected = ids[mask]
        lengths = np.bincount(selected, minlength=count)
        weight = gain[selected] / lengths[selected]
        rows.append(np.column_stack((run["states"][mask], run["actions"][mask], weight)))
    if not rows:
        return None
    samples = np.concatenate(rows).astype(np.float32)
    # Sampling the rows uniformly should reproduce the mean advantage
    # across *all* starts, including zero for any ties or dual failures.
    samples[:, -1] *= len(samples) / count
    return samples
