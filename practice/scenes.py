"""Bounded, anonymous Soccar starts for replay-based practice."""
import json
from itertools import combinations
from math import dist, hypot, sqrt
from pathlib import Path


_MAX_BYTES = 4_000_000
_MAX_PER_MODE = 512


def _number(value):
    # All replay measurements fit this range. Reject booleans, nonfinite
    # floats and enormous integers before passing anything to native physics.
    return type(value) in (int, float) and -10_000 <= value <= 10_000


def _vector(value, length=3):
    return isinstance(value, list) and len(value) == length and all(map(_number, value))


def _position(point, *, ball=False):
    if not _vector(point):
        return False
    x, y, z = abs(point[0]), abs(point[1]), point[2]
    # Leave some slack for compression and impacts. A keeper may be inside
    # the goal, but never start with the ball already across the line.
    inset = 60 if ball else 0
    return (inset <= z <= 2048 - inset and x <= 4096 - inset
            and x + y <= 8064 - sqrt(2) * inset
            and (y <= 5120 - inset or
                 (x <= 893 - inset and z <= 643 - inset and y <= (5120 if ball else 6000))))


def _car(car):
    return (isinstance(car, dict) and car.keys() == {"p", "v", "q", "omega", "boost"}
            and _position(car["p"])
            and _vector(car["v"]) and hypot(*car["v"]) <= 2600.02
            and _vector(car["omega"]) and hypot(*car["omega"]) <= 6.001
            and _vector(car["q"], 4) and abs(hypot(*car["q"]) - 1) < 0.01
            and _number(car["boost"]) and 0 <= car["boost"] <= 100)


def valid_scene(frame, size):
    """Check a complete alternating Blue/Orange roster and all measured state."""
    if not (isinstance(frame, dict)
            and frame.keys() == {"source", "ball", "ballVelocity", "ballSpin", "cars"}
            and frame["source"] in ("pro", "ssl", "elite")
            and _position(frame["ball"], ball=True)
            and _vector(frame["ballVelocity"]) and hypot(*frame["ballVelocity"]) <= 6010.02
            and _vector(frame["ballSpin"]) and hypot(*frame["ballSpin"]) <= 6.101
            and isinstance(frame["cars"], list) and len(frame["cars"]) == 2 * size
            and all(map(_car, frame["cars"]))):
        return False
    positions = [car["p"] for car in frame["cars"]]
    return (all(dist(p, frame["ball"]) >= 75 for p in positions)
            and all(dist(a, b) >= 35 for a, b in combinations(positions, 2)))


def load_scenes(path):
    """A missing or corrupt optional snapshot leaves procedural drills available."""
    empty = {1: [], 2: [], 3: []}
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            return empty
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return empty
    if not (isinstance(data, dict) and data.keys() == {"version", "modes"}
            and type(data["version"]) is int and data["version"] == 1
            and isinstance(data["modes"], dict) and data["modes"].keys() == {"1", "2", "3"}
            and all(isinstance(rows, list) and len(rows) <= _MAX_PER_MODE
                    for rows in data["modes"].values())):
        return empty
    return {size: [row for row in data["modes"][str(size)] if valid_scene(row, size)]
            for size in empty}
