"""Select and run local neural controllers without a training runtime."""
import os
from dataclasses import replace
from io import BytesIO
from math import prod
from functools import lru_cache
from time import time_ns
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np

from neural_features import (ACTOR_INPUTS, DEMOLISHED, FORECASTS, FRAME_WIDTHS, INPUTS, PRESENT,
                             BINS, EVENTS, KEY, PLAY, PLAYERS, RECURRENT, TRAITS, CONTEXT_SHAPES,
                             VERSION, History, commands, expand_projection, projection_shapes)
from neural_kickoff import TeamKickoff


# Match neural_model.Agent, including its training-only value head. No unrecognized
# tensors, compressed members, pickles or allocations from unchecked shapes.
SHAPES = {"version": (), "generation": (), "prior": (8, 3)}
for _prefix, _shape in (
        ("trunk.0", (256, INPUTS)), ("trunk.1", (256,)), ("trunk.3", (192, 256)),
        ("trunk.5", (128, 192)), ("actor", (24, ACTOR_INPUTS)), ("value", (1, 128)), ("future", (FORECASTS, 128))):
    SHAPES[_prefix + ".weight"] = _shape
    SHAPES[_prefix + ".bias"] = _shape[:1]
SHAPES.update(CONTEXT_SHAPES)


MODE_FILES = {size: f"approved-{size}.npz" for size in (1, 2, 3)}


def driver_path(path):
    """Leave legacy exports available to already running LAN drivers."""
    return path.with_suffix(f".v{VERSION}.npz")


def _versions(path):
    # Versioned filenames started at v4. Older snapshots are unsuffixed.
    for version in range(VERSION, 3, -1):
        yield path.with_suffix(f".v{version}.npz")
    yield path


def _preferred(path):
    return next((candidate for candidate in _versions(path) if candidate.exists()), path)


def controller_files(folder, shape, self_play=False):
    """Approved first with humans, newest candidate first in verified self-play."""
    if not shape or min(shape) < 1 or max(shape) > 3:
        return
    allow_preview = not (folder / "exhibition.disabled").exists()
    if self_play and allow_preview:
        yield _preferred(folder / "exhibition.npz"), True
    if shape[0] == shape[1]:
        yield _preferred(folder / MODE_FILES[shape[0]]), False
    yield _preferred(folder / "approved.npz"), False
    if not self_play and allow_preview:
        yield _preferred(folder / "exhibition.npz"), True


def _stamp(path):
    stat = path.stat()
    return path, stat.st_ino, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=12)
def _valid_export(stamp):
    try:
        load_approved(stamp[0])
        return True
    except Exception:
        return False


def ready(folder, teams, self_play=False):
    """Validate a controller before occupying a slot. Never block a release."""
    if not teams:
        return True
    shape = tuple(teams.count(t) for t in (0, 1))
    for path, _ in controller_files(folder, shape, self_play):
        try:
            if _valid_export(_stamp(path)):
                return True
        except OSError:
            continue
    return False


def load_approved(path, size=None):
    try:
        return _read_approved(path, size)
    except BadZipFile as exc:
        raise ValueError("Invalid controller archive") from exc


def _read_approved(path, size):
    # Validate the embedded team size even if someone renamed a valid export.
    # The trainer supplies it explicitly while verifying a temporary file.
    named_size = next((n for n, name in MODE_FILES.items()
                       if path in _versions(path.with_name(name))), None)
    if size is None:
        size = named_size
    elif type(size) is not int or size not in MODE_FILES or named_size not in (None, size):
        raise ValueError("Invalid controller mode")
    shapes = SHAPES if size is None else {**SHAPES, "size": ()}
    with path.open("rb") as file:
        raw = file.read(1_700_001)
    if not 0 < len(raw) <= 1_700_000:
        raise ValueError("Invalid controller size")
    weights = {}
    projections = {}
    with ZipFile(BytesIO(raw)) as archive:
        legacy = "context.merge.weight.npy" not in archive.namelist()
        if legacy:
            shapes = {key: shape for key, shape in shapes.items() if key not in CONTEXT_SHAPES}
        if sorted(archive.namelist()) != sorted(key + ".npy" for key in shapes):
            raise ValueError("Invalid controller tensors")
        for key, shape in shapes.items():
            shape = projections.get(key, shape)
            dtype = np.dtype(np.float32 if shape else np.int64)
            byte_count = prod(shape) * dtype.itemsize
            member = archive.getinfo(key + ".npy")
            if (member.compress_type != ZIP_STORED or member.compress_size != member.file_size
                    or not byte_count < member.file_size <= byte_count + 512):
                raise ValueError("Invalid tensor size")
            data = BytesIO(archive.read(member))
            if np.lib.format.read_magic(data) != (1, 0):
                raise ValueError("Unexpected tensor format")
            dims, _, kind = np.lib.format.read_array_header_1_0(data, max_header_size=512)
            if dims != shape or kind != dtype or data.tell() + byte_count != member.file_size:
                raise ValueError("Invalid controller tensor")
            data.seek(0)
            tensor = np.load(data, allow_pickle=False, max_header_size=512)
            if not np.isfinite(tensor).all():
                raise ValueError("Nonfinite controller tensor")
            if key == "version":
                if int(tensor) not in FRAME_WIDTHS or legacy != (int(tensor) < 6):
                    raise ValueError("Invalid controller version")
                projections = projection_shapes(int(tensor))
            weights[key] = tensor
    generation = int(weights.pop("generation"))
    version = int(weights.pop("version"))
    if size is not None and int(weights.pop("size")) != size:
        raise ValueError("Controller belongs to a different mode")
    if not 1 <= generation < 2**53:
        raise ValueError("Invalid controller generation")
    if version != VERSION:
        for key in projections:
            weights[key] = expand_projection(key, weights[key], version)
        # The memory layers are learned weights in v6 and newer. Only
        # pre-memory exports need a silent residual to preserve their logits.
        if legacy:
            weights.update((key, np.zeros(shape, np.float32)) for key, shape in CONTEXT_SHAPES.items())
    return generation, weights


def motion_prior(inputs):
    """Match neural_model.motion_prior without loading torch in the game."""
    cars = inputs[38:133].reshape(5, 19)
    angle = cars[:, 14] * (6 * .20) * cars[:, 16]
    c, s = np.cos(angle), np.sin(angle)
    vx, vy, vz = cars[:, 3:6].T
    delta = np.stack((vx * c - vy * s, vx * s + vy * c, vz), -1) * (2300 * .5)
    toward = inputs[9:12] - cars[:, :3]
    gap = np.maximum(1 / 5200, np.linalg.norm(toward, axis=-1))
    projected = (delta * toward).sum(-1) / gap
    threshold = np.maximum(150., .4 * np.linalg.norm(delta, axis=-1))
    scores = np.stack((projected - threshold, np.zeros_like(projected), -projected - threshold), -1)
    return np.clip(scores / 120, -4., 3.)


def _context(weights, x, active):
    """Same recurrence and two attention pools as neural_model.Context, without torch."""
    def project(name, values):
        return np.einsum("...j,ij->...i", values, weights["context." + name + ".weight"])

    events = x[PLAY].reshape(BINS, EVENTS)
    encoded = project("events", events)
    gates = (events[:, :1] > 0) / (1 + np.exp(np.clip(1.5 - encoded[:, :RECURRENT], -80., 80.)))
    state = np.zeros(RECURRENT, np.float32)
    for update, value in zip(gates, np.tanh(encoded[:, RECURRENT:])):
        state += update * (value - state)
    cars = np.concatenate((x[38:133].reshape(5, 19), x[PLAYERS].reshape(5, TRAITS)), axis=1)
    players = project("player", cars)
    query = project("query", np.concatenate((x[:38], state)))
    scores = (players[:, :KEY] * query).sum(1) * (KEY ** -.5)
    w = np.exp(np.clip(scores, -12., 12.)) * active
    def pool(indices):
        return (w[indices, None] * players[indices, KEY:]).sum(0) / (1. + w[indices].sum())
    return project("merge", np.concatenate((state, pool(slice(0, 2)), pool(slice(2, 5)))))


def logits(weights, inputs):
    def linear(layer, x):
        # Small matrix-vector products run on one thread per decision.
        return np.einsum("ij,j->i", weights[layer + ".weight"], x) + weights[layer + ".bias"]

    def silu(x):
        with np.errstate(over="ignore"):
            return x / (1 + np.exp(-x))

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        x = linear("trunk.0", inputs)
        x -= x.mean()
        x /= np.sqrt((x * x).mean() + np.float32(1e-5))
        x = silu(x * weights["trunk.1.weight"] + weights["trunk.1.bias"])
        x = silu(linear("trunk.3", x))
        x = silu(linear("trunk.5", x))
        active = (inputs[PRESENT] == 1) & (inputs[DEMOLISHED] == 0)
        if weights["context.merge.weight"].any():
            x += _context(weights, inputs, active)
        forecast = linear("future", x)
        movement = forecast[9:24].reshape(5, 3) + motion_prior(inputs)
        movement = np.exp(movement - movement.max(axis=1, keepdims=True))
        movement /= movement.sum(axis=1, keepdims=True)
        movement[~active] = 0
        contact = np.exp(forecast[24:] - forecast[24:].max())
        policy = linear("actor", np.concatenate((x, movement.ravel(), contact / contact.sum())))
        result = policy.reshape(8, 3) + weights["prior"]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite controller output")
    return result


class Exhibition:
    """Hold a common latest snapshot, with optional team-specific generation pins."""
    def __init__(self, folder):
        self.folder = folder
        self.roster = self.model = None
        self.time = None
        self.ended = False
        self.pins = {}
        self.models = {}
        self.size = None

    def configure(self, roster, now, scores, pins=None, size=None):
        # Each ID and side is verified against the live custom-bot config by
        # the caller. Keep the snapshot across goals and demos.
        restart = self.ended or (self.time is not None and now < self.time - 1 and now < 15 and scores == (0, 0))
        self.time = now
        if roster == self.roster and not restart and self.pins == (pins or {}) and self.size == size:
            return
        self.ended = False
        self.roster = roster
        self.model = None
        self.pins, self.models, self.size = pins or {}, {}, size
        if roster is None:
            return
        for team, generation in self.pins.items():
            try:
                from lan_models import load_pinned
                self.models[team] = load_pinned(self.folder, generation, size)
            except Exception:
                self.models[team] = None  # Never substitute another generation.
        if (self.folder / "exhibition.disabled").exists() or all(t in self.pins for _, t, _ in roster):
            return
        try:
            self.model = load_approved(_preferred(self.folder / "exhibition.npz"))
        except Exception:
            pass  # An approved neural export can still drive these seats.

    def receipt(self):
        if self.model is not None and not self.pins and len({t for _, t, _ in self.roster}) == 2:
            return {"generation": self.model[0],
                    "cars": [dict(number=n, team=t, neural=True) for _, t, n in self.roster]}

    def assigned(self):
        sides = [None, None]
        for _, team, _ in self.roster or ():
            model = self.models.get(team, self.model)
            if model is not None:
                sides[team] = model[0]
        return sides if any(sides) else None


class Approved:
    """Shared by the cars in a single driver process, under the fleet lock."""

    def __init__(self, live):
        self.live = live
        self.folder = live.path.parent / "neural"
        self.exhibition = Exhibition(self.folder)
        self.stamp = self.model = None
        self.shape = None
        self.scores, self.joined = None, set()
        self.seats = {}
        self.reported = None
        self.report_at = None

    def select(self, seat, frame, shape):
        # The trainer could publish between two cars' kickoff packets. Pin
        # one selection (including fallback) for all seats in the same play.
        if (self.shape == shape and self.scores == frame.scores and seat not in self.joined
                and frame.time >= self.started - 0.5):
            self.joined.add(seat)
            return self.selection
        self.shape = shape
        self.scores, self.started, self.joined = frame.scores, frame.time, {seat}
        self.selection = None, False
        for path, preview in controller_files(self.folder, shape, self_play=os.getenv("NORM_LAN_LATEST") == "1"):
            try:
                stamp = _stamp(path)
                if stamp != self.stamp:
                    self.model, self.stamp = load_approved(path), stamp
                self.selection = self.model, preview
                break
            except Exception:
                continue  # Try only other compatible neural exports.
        return self.selection

    def report(self, seat, generation, now):
        if generation is None:
            self.seats.pop(seat, None)
        else:
            self.seats[seat] = (seat.size if seat.trial is None else None, generation, seat.preview)
        generations = set(self.seats.values())
        current = next(iter(generations)) if len(generations) == 1 else (None, None, False)
        if (self.report_at is not None and self.reported == current
                and -0.5 <= now - self.report_at < 1):
            return
        self.report_at, self.reported = now, current
        if self.live.telemetry:
            size, generation, preview = current
            trial = self.exhibition.receipt()
            assigned = None if trial else self.exhibition.assigned()
            self.live.telemetry._queue(self.folder / "live.json", {
                "version": 1, "pid": os.getpid(), "generation": generation, "updated": time_ns() // 1_000_000,
                **({"size": size} if size is not None and not trial else {}),
                **({"preview": True} if preview and not trial else {}),
                **({"exhibition": trial} if trial else {}),
                **({"assigned": assigned} if assigned else {}),
            })


def team_shape(cars):
    counts = tuple(sum(c.team == t for c in cars) for t in (0, 1))
    if sum(counts) == len(cars) and 1 <= min(counts) <= max(counts) <= 3:
        return counts


class NeuralSeat:
    """One 15 Hz input history per assigned car. Hold its last command between decisions."""

    def __init__(self, live, objective=None):
        if not hasattr(live, "approved"):
            live.approved = Approved(live)
        self.approved = live.approved
        self.objective = objective
        self.model = self.size = self.shape = None
        self.preview = False
        self.boundary = True
        self.trial = None
        self.lineup = self.clock = None
        self.reset()

    def reset(self, boundary=False, *, new_match=False):
        self.boundary |= boundary
        self.history = self.controls = self.due = None
        self.kickoff = TeamKickoff()
        previous = getattr(self, "memory", None)
        self.memory = History(self.objective, previous.match if previous and not new_match else None)
        self.touched = False

    def track_match(self, roster, now, ended):
        # Packet indices can be reused when a player leaves. Do not give
        # a substitute another driver's tendencies, even on the same team.
        if ended or self.lineup != roster or (self.clock is not None and now < self.clock):
            self.reset(boundary=True, new_match=True)
        self.lineup, self.clock = roster, now

    def step(self, frame, player_id=None):
        exhibition = self.approved.exhibition
        shape = team_shape((frame.me, *frame.others))
        choices = getattr(exhibition, "models", {})
        trial = choices.get(frame.me.team, exhibition.model)
        if frame.me.team in choices and trial is None:
            return None
        if self.trial is not trial or shape != self.shape:
            self.trial = trial
            # A changed lineup invalidates held inputs and per-car history.
            self.reset(boundary=True, new_match=True)
        if self.boundary:
            self.shape = shape
            self.size = shape[0] if shape and shape[0] == shape[1] else None
            self.preview = False
            if not shape:
                self.model = None
            elif self.trial is not None:
                self.model = self.trial if any(pid == player_id for pid, _, _ in exhibition.roster) else None
            else:
                self.model, self.preview = self.approved.select(self, frame, shape)
            self.boundary = False
        if self.model is None:
            return None
        self.touched |= frame.touched
        # Release the kickoff immediately, even between 15 Hz decisions.
        if self.kickoff.start is not None and self.kickoff.finished(frame):
            self.due = None
        if self.due is not None and frame.time + 0.0001 < self.due:
            return self.controls
        try:
            current = self.memory.observe(replace(frame, touched=self.touched), self.controls)
            previous, last = (current, current) if self.memory.fresh else self.history
            action = logits(self.model[1], np.concatenate((current, previous))).argmax(-1)
            if np.any(action[5:] > 1):
                raise ValueError("Invalid button")
            controls = commands(action.tolist())
            # Only coordinate live team spawns after successful inference.
            # Keep the controls actually sent in the next observation.
            self.controls = self.kickoff.apply(frame, controls) if self.objective is None else controls
        except Exception:
            self.model = None
            return None
        self.history, self.touched = (last, current), False
        # Keep a stable clock despite packet jitter. Do not replay skipped decisions.
        if self.due is None or frame.time - self.due >= 1 / 15:
            self.due = frame.time
        self.due += 1 / 15
        return self.controls
