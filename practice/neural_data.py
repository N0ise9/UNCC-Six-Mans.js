"""Anonymous, time-aligned controller examples from the local replay sampler."""
import json
from math import dist
from pathlib import Path
from stat import S_ISREG

import numpy as np

from arena import Car, Frame
from neural_features import labels, observe
from scenes import valid_scene
from simulation import _replay_car


_MAX_BYTES = 32_000_000
_LIMITS = {"train": 1000, "check": 250}


def _snapshot(path, previous=None):
    """Read one atomic snapshot. An unchanged generation needs only a stat."""
    try:
        info = path.lstat()
        stamp = info.st_ino, info.st_mtime_ns, info.st_size
        if stamp == previous or not S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_BYTES:
            return None
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) != info.st_size:
            return None
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError, OverflowError):
        return None
    if (not isinstance(data, dict) or data.keys() != {"version", "train", "check"}
            or type(data["version"]) is not int or data["version"] != 1
            or any(not isinstance(data[k], list) or len(data[k]) > n for k, n in _LIMITS.items())):
        return None
    return stamp, data


def _scenes(clip):
    """Reject a broken window as a unit. Never close a gap by dropping a tick."""
    if (not isinstance(clip, dict) or clip.keys() != {"size", "source", "frames"}
            or type(clip["size"]) is not int or clip["size"] not in (1, 2, 3)
            or not isinstance(clip["frames"], list) or not 6 <= len(clip["frames"]) <= 10):
        return None
    result = []
    for frame in clip["frames"]:
        if (not isinstance(frame, dict) or frame.keys() != {"ball", "ballVelocity", "ballSpin", "cars"}
                or not isinstance(frame["cars"], list) or len(frame["cars"]) != 2 * clip["size"]):
            return None
        cars = []
        for row in frame["cars"]:
            if not isinstance(row, dict) or not isinstance(row.get("controls", {}), dict):
                return None
            cars.append({k: v for k, v in row.items() if k != "controls"})
        scene = dict(frame, source=clip["source"], cars=cars)
        if not valid_scene(scene, clip["size"]):
            return None
        # Allow the reader's sub-tick jitter but reject a teleport or respawn.
        if result and (dist(scene["ball"], result[-1]["ball"]) > 1250 or
                       any(dist(a["p"], b["p"]) > 600 for a, b in zip(cars, result[-1]["cars"]))):
            return None
        result.append(scene)
    return result


def held_scenes(path):
    """One physical start per held-out clip, with no recorded actions or future."""
    result = {1: [], 2: [], 3: []}
    snapshot = _snapshot(Path(path))
    if snapshot:
        for clip in snapshot[1]["check"]:
            scenes = _scenes(clip)
            if scenes:
                result[clip["size"]].append(scenes[0])
    return result


def _car(slot, row):
    # Use the same quaternion convention and initial contact estimate as a drill.
    state = _replay_car(row)
    angle = state.rot_mat.as_angle()
    return Car(slot, slot % 2, tuple(row["p"]), tuple(row["v"]), angle.yaw, row["boost"],
               state.is_on_ground, angle.pitch, angle.roll, angular=tuple(row["omega"]))


def _future(scene, slot, direction):
    def vector(v, scale):
        return direction * v[0] / scale, direction * v[1] / scale, v[2] / scale

    car = scene["cars"][slot]
    return (*vector(car["v"], 2300), *vector(car["omega"], 6), *vector(scene["ballVelocity"], 6000))


def _compile(clips):
    inputs, targets, future = [], [], []
    used = 0
    for clip in clips:
        scenes = _scenes(clip)
        if not scenes:
            continue
        before = len(inputs)
        previous = None
        for tick, scene in enumerate(scenes[:-2]):
            cars = tuple(_car(i, row) for i, row in enumerate(scene["cars"]))
            current = []
            for slot, car in enumerate(cars):
                frame = Frame(tick / 8, car, cars[:slot] + cars[slot + 1:], tuple(scene["ball"]),
                              tuple(scene["ballVelocity"]), spin=tuple(scene["ballSpin"]))
                current.append(observe(frame))
                if previous is None:
                    continue
                target = labels(clip["frames"][tick]["cars"][slot].get("controls", {}))
                if all(label == -1 for label in target):
                    continue
                inputs.append(np.concatenate((current[slot], previous[slot])))
                targets.append(target)
                # The later measurement is a target only. Never carry history
                # across clips, change seats, or include controls in the state.
                future.append(_future(scenes[tick + 2], slot, car.direction))
            previous = current
        used += len(inputs) > before
    if not inputs:
        return 0, None
    return used, (np.asarray(inputs, dtype=np.float32), np.asarray(targets, dtype=np.int64),
                  np.asarray(future, dtype=np.float32))


class ReplayData:
    """Freeze independent example tables until the next generation refresh."""

    def __init__(self, path):
        self.path = Path(path)
        self._stamp = None
        self.clips = self.held_clips = 0
        self._train = self._check = None
        self.refresh()

    def refresh(self):
        snapshot = _snapshot(self.path, self._stamp)
        if snapshot is None:
            return False
        stamp, data = snapshot
        train = _compile(data["train"])
        check = _compile(data["check"])
        self.clips, self._train = train
        self.held_clips, self._check = check
        self._stamp = stamp
        return True

    def sample(self, n, rng, *, held=False):
        table = self._check if held else self._train
        if table is None or n <= 0:
            return None
        indices = rng.choices(range(len(table[0])), k=n)
        return tuple(column[indices] for column in table)
