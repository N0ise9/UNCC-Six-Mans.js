"""Read-only CPU sparring for GPU or competitive snapshots and their starting driver.

Each seed produces four runs. The candidate and parent each play Blue and
Orange against the same opponent. Twelve-second probes exercise varied
openings. Use --seconds 300 for five-minute games with overtime.
"""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
from random import Random

if __name__ == "__main__":
    import os

    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import torch

from gpu_moves import restore
import match_free_play
from match_controls import _validate as _validate_actor
from match_exchange import Exercise
from match_freedom import Direct, DirectLearner
from match_learn import export
from match_live import _validate
from match_openings import METRICS as OPENING_METRICS, SETTLE
from match_regulation import SECONDS
from match_rollout import MOTOR_HZ, STARTS
from neural_sparring import available
from policy import HOME

STATS = (
    "goalsFor",
    "goalsAgainst",
    "shots",
    "shotGoals",
    "saves",
    "touches",
    "openTouches",
    "ownGoalTouches",
    "kickoffWins",
    "kickoffAttempts",
    "ourPossessions",
    "theirPossessions",
    "pressureWins",
    "boostPickups",
    "largeBoostPickups",
    "boosts",
    "jumps",
    "decisions",
)


def _academy():
    """Read the exact motor catalogue used by Adapter, without rebuilding it."""
    from match_skills import _catalogue, _status

    root = HOME / "academy"
    generation = _status(root)
    rows = _catalogue(root, HOME / "match" / "skills", generation)
    return dict(run=int(rows["run"][0]), generation=generation, count=len(rows))


def _updates(candidate, parent):
    if "competitiveUpdates" in candidate:
        return dict(
            competitiveUpdates=candidate["competitiveUpdates"],
            parentUpdates=parent["competitiveUpdates"],
        )
    return dict(
        gpuUpdates=candidate.get("gpuUpdates", 0),
        parentUpdates=parent.get("gpuUpdates", 0),
    )


def _drivers(candidate, parent):
    generation = parent.get("generation")
    if (
        type(generation) is not int
        or generation < 0
        or type(candidate.get("generation")) is not int
        or candidate.get("generation") != generation
    ):
        raise ValueError("Expected two snapshots from the same parent generation")
    competitive = "competitiveUpdates" in candidate or "competitiveUpdates" in parent
    if competitive:
        for snapshot in (candidate, parent):
            academy = snapshot.get("academy")
            if (
                "gpuUpdates" in snapshot
                or type(snapshot.get("competitiveUpdates")) is not int
                or snapshot["competitiveUpdates"] < 0
                or not isinstance(academy, dict)
                or set(academy) != {"run", "generation", "count"}
                or any(type(v) is not int for v in academy.values())
            ):
                raise ValueError("Invalid competitive snapshot or mixed sources")
        if (
            parent["competitiveUpdates"] != 0
            or candidate["academy"] != parent["academy"]
            or parent["academy"] != _academy()
        ):
            raise ValueError(
                "Expected the original competitive parent and its certified Academy"
            )
    for key in ("foundation", "moves"):
        a, b = candidate.get(key), parent.get(key)
        if not a or not b:
            raise ValueError(f"Both snapshots require frozen {key}")
        if key == "foundation":
            same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        elif competitive:
            # Competition trains the selector and retains new demonstrations.
            # The original certified launch table must stay identical. Both
            # complete libraries are independently checked by restore below.
            same = len(a) == len(b) and torch.equal(a[0], b[0])
        else:
            same = len(a) == len(b) and all(torch.equal(u, v) for u, v in zip(a, b))
        if not same:
            raise ValueError(f"Snapshots disagree on frozen {key}")
    foundation = export(parent["foundation"])
    _validate(foundation)

    def driver(snapshot):
        with torch.random.fork_rng(devices=[]):
            model = DirectLearner("cpu")
        model.model.load_state_dict(snapshot["model"], strict=True)
        weights = model.export().weights
        _validate_actor(weights)
        return Direct(weights, restore(snapshot["moves"]))

    return foundation, {"candidate": driver(candidate), "parent": driver(parent)}


def _play(foundation, driver, size, side, rival, start, seed, seconds):
    if seconds == SECONDS:
        trial = match_free_play.exam(HOME, foundation, driver, size, side, rival, seed)
    else:
        # The public play() entry point limits Nexto to kickoff-only probes.
        # Use the same deterministic exam path with a fixed-length exercise.
        # No training, sampling, trajectory, teacher or exchange is enabled.
        trial = match_free_play._rollout(
            HOME,
            foundation,
            driver,
            size,
            side,
            Exercise(start, "probe", rival),
            seed,
            seconds,
            False,
            False,
            0,
            exam_interval=seconds * MOTOR_HZ,
        )
    with closing(trial):
        result = next(row for row in trial if "remaining" not in row)
    counts = result["counts"]
    if (
        result["paths"]
        or counts["games"] != 1
        or (result["mode"], result["side"], result["rival"]) != (size, side, rival)
    ):
        raise RuntimeError("Invalid sparring trial")
    stats = {**counts, **result["finalStats"]}
    row = {key: int(stats.get(key, 0)) for key in STATS}
    if seconds == SECONDS:
        clock = result["regulation"]
        if (
            clock["seconds"] != SECONDS
            or clock["ticks"] < SECONDS * MOTOR_HZ + clock["overtimeTicks"]
        ):
            raise RuntimeError("Incomplete regulation game")
        row.update(
            capped=int(clock["capped"]),
            overtimeTicks=clock["overtimeTicks"],
            wins=counts["wins"],
            losses=counts["losses"],
            draws=counts["draws"],
        )
    elif row["decisions"] != seconds * MOTOR_HZ * size:
        raise RuntimeError("Incomplete sparring probe")
    return row


def kickoffs(candidate, parent, *, team_size=3, seeds=10, seed=6923719):
    """Measure the settled play separately from arrival. No Academy drill cue."""
    if (
        any(type(x) is not int for x in (team_size, seeds, seed))
        or team_size not in (1, 2, 3)
        or not 1 <= seeds <= 1000
    ):
        raise ValueError("Expected 1 to 3 cars and 1 to 1000 seed pairs")
    if not available(HOME / "sparring" / "nexto"):
        raise RuntimeError("The installed Nexto opponent is missing or unverified")
    foundation, drivers = _drivers(candidate, parent)
    rng = Random(seed)
    totals = {name: Counter() for name in drivers}
    rows = []
    for _ in range(seeds):
        number = rng.getrandbits(64)
        for side, color in enumerate(("blue", "orange")):
            row = dict(seed=number, color=color)
            for name, driver in drivers.items():
                result = match_free_play.play(
                    HOME,
                    foundation,
                    driver,
                    team_size,
                    side,
                    "kickoff",
                    number,
                    6,
                    False,
                    kickoff_test=True,
                )
                counts = result.get("kickoffs", {})
                if (
                    result["paths"]
                    or counts.get("games") != 1
                    or sum(counts.get(k, 0) for k in ("wins", "neutral", "losses")) != 1
                ):
                    raise RuntimeError("Incomplete Nexto kickoff check")
                stats = {k: int(counts.get(k, 0)) for k in OPENING_METRICS}
                for key in ("wins", "neutral", "losses"):
                    stats["firstThen" + key.title()] = stats["first"] * stats[key]
                totals[name].update(stats)
                row[name] = stats
            rows.append(row)
    return dict(
        generation=parent["generation"],
        **_updates(candidate, parent),
        controller="academy",
        opponent="Nexto",
        mode="kickoff",
        teamSize=team_size,
        seed=seed,
        runsPerDriver=len(rows),
        settleSeconds=SETTLE / MOTOR_HZ,
        totals=totals,
        pairedRuns=rows,
    )


def compare(
    candidate,
    parent,
    *,
    opponent="Nexto",
    team_size=3,
    seconds=12,
    seeds=1,
    seed=938241,
):
    if (
        any(type(x) is not int for x in (team_size, seconds, seed, seeds))
        or opponent not in ("protected", "Nexto")
        or team_size not in (1, 2, 3)
        or not 1 <= seeds <= 1000
        or not (1 <= seconds <= 12 or seconds == SECONDS)
    ):
        raise ValueError(
            "Expected protected or Nexto, 1–3 cars, 1–1000 seeds and 1–12 or 300 seconds"
        )
    if opponent == "Nexto" and not available(HOME / "sparring" / "nexto"):
        raise RuntimeError("The installed Nexto opponent is missing or unverified")
    foundation, drivers = _drivers(candidate, parent)
    rng = Random(seed)
    totals = {name: Counter() for name in drivers}
    rows = []
    pairs = dict(ahead=0, tied=0, behind=0)
    for index in range(seeds):
        number = rng.getrandbits(64)
        start = "kickoff" if seconds == SECONDS else STARTS[index % len(STARTS)]
        net = Counter()
        for side, color in enumerate(("blue", "orange")):
            row = dict(seed=number, color=color, start=start)
            for name, actor in drivers.items():
                stats = _play(
                    foundation, actor, team_size, side, opponent, start, number, seconds
                )
                row[name] = stats
                totals[name].update(stats)
                net[name] += stats["goalsFor"] - stats["goalsAgainst"]
            rows.append(row)
        margin = net["candidate"] - net["parent"]
        pairs["ahead" if margin > 0 else "behind" if margin < 0 else "tied"] += 1
    return dict(
        generation=parent["generation"],
        **_updates(candidate, parent),
        controller="academy",
        opponent=opponent,
        mode="regulation" if seconds == SECONDS else "probe",
        teamSize=team_size,
        seconds=seconds,
        seed=seed,
        runsPerDriver=len(rows),
        candidateGoalDifferenceBySeed=pairs,
        totals=totals,
        pairedRuns=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--opponent", choices=("Nexto", "protected"), default="Nexto")
    parser.add_argument("--team-size", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=938241)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--seconds", type=int, default=12)
    duration.add_argument(
        "--kickoffs",
        action="store_true",
        help="Compare first touch and the settled play against Nexto",
    )
    args = vars(parser.parse_args())
    openings = args.pop("kickoffs")
    if openings:
        if args.pop("opponent") != "Nexto":
            parser.error("Kickoff checks require Nexto")
        args.pop("seconds")
    torch.set_num_threads(1)
    for name in ("candidate", "parent"):
        args[name] = torch.load(args[name], map_location="cpu", weights_only=True)
    print(json.dumps((kickoffs if openings else compare)(**args), indent=2))
