"""Anonymous, time-aligned controller examples from the local replay sampler."""
from concurrent.futures import ProcessPoolExecutor
import json
from math import dist, hypot
import multiprocessing
from pathlib import Path
from stat import S_ISREG
from time import monotonic

import numpy as np

from arena import Car, Frame
from neural_features import History, labels
from neural_memory import Memory
from neural_replay_quality import compare_training_rows, supervision
from scenes import valid_scene
from simulation import _replay_car


_MAX_BYTES = 32_000_000
_MAX_TICKS = 128  # 8 Hz including the two lookahead samples.
_LIMITS = {"train": 1000, "check": 250}
# The importer groups GC and other high-level recordings without a
# confirmed pro or all-SSL roster under "elite".
REPLAY_WEIGHTS = {"pro": 1., "ssl": .95, "elite": .65}


def _stamp(path):
    try:
        info = path.lstat()
    except OSError:
        return None
    if S_ISREG(info.st_mode) and 0 < info.st_size <= _MAX_BYTES:
        return info.st_ino, info.st_mtime_ns, info.st_size


def _snapshot(path, previous=None):
    """Read one atomic snapshot. An unchanged generation needs only a stat."""
    stamp = _stamp(path)
    if stamp is None or stamp == previous:
        return None
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) != stamp[2] or _stamp(path) != stamp:
            return None
        data = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError, OverflowError):
        return None
    if (not isinstance(data, dict) or data.keys() != {"version", "train", "check"}
            or type(data["version"]) is not int or data["version"] != 1
            or any(not isinstance(data[k], list) or len(data[k]) > n for k, n in _LIMITS.items())):
        return None
    # Bound compiled observation arrays by the previous ten-tick maximum
    # per cache slot, even for unusually compact or malformed snapshots.
    for split, slots in _LIMITS.items():
        if sum(len(c["frames"]) for c in data[split] if isinstance(c, dict)
               and isinstance(c.get("frames"), list)) > slots * 10:
            return None
    return stamp, data


def _scenes(clip):
    """Reject a broken window as a unit. Never close a gap by dropping a tick."""
    if (not isinstance(clip, dict) or clip.keys() != {"size", "source", "frames"}
            or type(clip["size"]) is not int or clip["size"] not in (1, 2, 3)
            or not isinstance(clip["frames"], list) or not 6 <= len(clip["frames"]) <= _MAX_TICKS):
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


def _movement(start, ball, end):
    """Classify actual half-second displacement along the initial line to the ball."""
    x, y, z = start
    dx, dy, dz = end[0] - x, end[1] - y, end[2] - z
    bx, by, bz = ball[0] - x, ball[1] - y, ball[2] - z
    # A stationary car cannot be labeled a challenge just because the ball
    # moved towards it. Require meaningful progress and a directional bias.
    projected = (dx * bx + dy * by + dz * bz) / max(1., hypot(bx, by, bz))
    threshold = max(150., .4 * hypot(dx, dy, dz))
    return 0 if projected >= threshold else 2 if projected <= -threshold else 1


def _other_targets(frame, movements):
    """Match observe's two teammates and three rivals at the observation tick."""
    if movements is None:
        return (-1,) * 5
    me = frame.me
    def distance(car):
        return sum((a - b) ** 2 for a, b in zip(car.pos, me.pos))

    mates, rivals = [], []
    for car in sorted(frame.others, key=distance):
        # The anonymous replay seat stays fixed, even when cars subsequently
        # cross. Never reorder using a position from the future frame.
        (mates if car.team == me.team else rivals).append(movements[car.id])
    return (*mates, *([-1] * (2 - len(mates))), *rivals, *([-1] * (3 - len(rivals))))


def _compile(clips, weighted=False, *, links=None, same_game=False):
    inputs, targets, future = [], [], []
    protected = []
    used = 0
    profiles = None
    for clip in clips:
        scenes = _scenes(clip)
        if not scenes:
            continue
        before = len(inputs)
        previous = None
        # Only the streaming decoder guarantees one fixed roster in time
        # order. The rotating cache deliberately carries no game identity.
        # Reset the play at every clip, never infer motion across a gap.
        if profiles is None or not same_game:
            profiles = [Memory() for _ in scenes[0]["cars"]]
        histories = [History(match=profile) for profile in profiles]
        last = [-1] * len(histories)
        for tick, scene in enumerate(scenes[:-2]):
            cars = tuple(_car(i, row) for i, row in enumerate(scene["cars"]))
            # The last two eligible control rows still have the quarter-second
            # target. Mask only the missing half-second movement labels.
            movements = None
            if tick + 4 < len(scenes):
                later = scenes[tick + 4]["cars"]
                movements = [_movement(c.pos, scene["ball"], later[c.id]["p"]) for c in cars]
            current = []
            for slot, car in enumerate(cars):
                frame = Frame(tick / 8, car, cars[:slot] + cars[slot + 1:], tuple(scene["ball"]),
                              tuple(scene["ballVelocity"]), spin=tuple(scene["ballSpin"]))
                # Only the previous replicated controls are available at
                # this decision. Keep the target and future strictly hidden.
                prior = clip["frames"][tick - 1]["cars"][slot].get("controls") if tick else None
                current.append(histories[slot].observe(frame, prior))
                if previous is None:
                    continue
                target = labels(clip["frames"][tick]["cars"][slot].get("controls", {}))
                if all(label == -1 for label in target):
                    last[slot] = -1
                    continue
                if links is not None:
                    # Keep held-out timing adjacent within one seat and one
                    # clip. The index never enters a training row or the model.
                    links.append(last[slot])
                    last[slot] = len(inputs)
                inputs.append(np.concatenate((current[slot], previous[slot])))
                targets.append(target)
                # The later measurement is a target only.
                weight = ()
                if weighted:
                    confidence, comparison, success = supervision(scenes, tick, slot, target)
                    protected.append(success)
                    weight = (REPLAY_WEIGHTS[clip["source"]], confidence, comparison)
                future.append((*_future(scenes[tick + 2], slot, car.direction),
                               *_other_targets(frame, movements), *weight))
            previous = current
        used += len(inputs) > before
    if not inputs:
        return 0, None
    table = (np.asarray(inputs, dtype=np.float32), np.asarray(targets, dtype=np.int64),
             np.asarray(future, dtype=np.float32))
    if weighted:
        compare_training_rows(*table, protected, used)
    return used, table


def _prepare_tables(path, previous):
    snapshot = _snapshot(path, previous)
    if snapshot is None:
        return None
    stamp, data = snapshot
    links = []
    check = _compile(data["check"], links=links)
    return stamp, _compile(data["train"], weighted=True), check, np.asarray(links, dtype=np.int32)


class ReplayData:
    """Freeze independent example tables until the next generation refresh."""

    def __init__(self, path):
        self.path = Path(path)
        self._stamp = None
        self.clips = self.held_clips = 0
        self._train = self._check = None
        self.check_links = None
        self._pool = self._job = None
        self._retry = 0.
        self.background = False
        self.refresh()

    def refresh(self):
        """Swap both tables together only at a generation boundary."""
        if self.background:
            if self._job is None:
                if monotonic() < self._retry or _stamp(self.path) in (None, self._stamp):
                    return False
                try:
                    if self._pool is None:
                        self._pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"))
                    self._job = self._pool.submit(_prepare_tables, self.path, self._stamp)
                except (OSError, RuntimeError):
                    self._failed()
                return False
            if not self._job.done():
                return False
            job, self._job = self._job, None
            try:
                result = job.result()
            except (OSError, RuntimeError, MemoryError, ValueError, TypeError, OverflowError):
                self._failed()
                return False
            if result is None:
                self._retry = monotonic() + 5
                return False
            if result[0] != _stamp(self.path):
                return False
        else:
            result = _prepare_tables(self.path, self._stamp)
        if result is None:
            return False
        stamp, train, check, links = result
        self.clips, self._train = train
        self.held_clips, self._check = check
        self.check_links = links
        self._stamp = stamp
        return True

    def _failed(self):
        print("Replay refresh deferred. Keeping the previous examples.", flush=True)
        self.close()
        self._retry = monotonic() + 30

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = self._job = None

    @staticmethod
    def _draw(table, n, rng):
        if table is None or n <= 0:
            return None
        indices = rng.choices(range(len(table[0])), k=n)
        return tuple(column[indices] for column in table)

    def training_sample(self, n, rng):
        """Rank and comparison labels remain targets, never policy inputs."""
        return self._draw(self._train, n, rng)

    def sample(self, n, rng, *, held=False):
        sample = self._draw(self._check if held else self._train, n, rng)
        if sample is None:
            return None
        x, y, future = sample
        return x, y, future[:, :14]

    def intent_check(self):
        """All held-out observations and targets, never sampled training rows."""
        if self._check is None:
            return None
        return self._check[0], self._check[2]
