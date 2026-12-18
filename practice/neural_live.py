"""Run approved models or an opt-in all-bot exhibition without a training runtime."""
import os
from dataclasses import replace
from io import BytesIO
from math import prod
from random import SystemRandom
from time import time_ns
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from neural_features import (ACTOR_INPUTS, DEMOLISHED, FORECASTS, FRAME_WIDTHS, INPUTS, PRESENT,
                             VERSION, commands, expand_projection, observe, projection_shapes)


# Match neural_model.Agent, including its training-only value head. No unrecognized
# tensors, compressed members, pickles or allocations from unchecked shapes.
SHAPES = {"version": (), "generation": (), "prior": (8, 3)}
for _prefix, _shape in (
        ("trunk.0", (256, INPUTS)), ("trunk.1", (256,)), ("trunk.3", (192, 256)),
        ("trunk.5", (128, 192)), ("actor", (24, ACTOR_INPUTS)), ("value", (1, 128)), ("future", (FORECASTS, 128))):
    SHAPES[_prefix + ".weight"] = _shape
    SHAPES[_prefix + ".bias"] = _shape[:1]


MODE_FILES = {size: f"approved-{size}.npz" for size in (1, 2, 3)}


def load_approved(path, size=None):
    # Validate the embedded team size even if someone renamed a valid export.
    # The trainer supplies it explicitly while verifying a temporary file.
    named_size = next((n for n, name in MODE_FILES.items() if path.name == name), None)
    if size is None:
        size = named_size
    elif type(size) is not int or size not in MODE_FILES or named_size not in (None, size):
        raise ValueError("Invalid controller mode")
    shapes = SHAPES if size is None else {**SHAPES, "size": ()}
    with path.open("rb") as file:
        raw = file.read(800_001)
    if not 0 < len(raw) <= 800_000:
        raise ValueError("Invalid controller size")
    weights = {}
    projections = {}
    with ZipFile(BytesIO(raw)) as archive:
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
                if int(tensor) not in FRAME_WIDTHS:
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
        movement = linear("future", x)[9:].reshape(5, 3) + motion_prior(inputs)
        movement = np.exp(movement - movement.max(axis=1, keepdims=True))
        movement /= movement.sum(axis=1, keepdims=True)
        movement[~active] = 0
        policy = linear("actor", np.concatenate((x, movement.ravel())))
        result = policy.reshape(8, 3) + weights["prior"]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite controller output")
    return result


class Exhibition:
    """A local six-Norm match may opt into a separate, unapproved checkpoint."""
    def __init__(self, folder):
        self.folder = folder
        self.roster = self.model = None
        self.selected = frozenset()
        self.time = None
        self.ended = self.drawn = False

    def configure(self, roster, now, scores):
        # Each ID and side is verified against the live custom-bot config by
        # the caller. Keep the draw and the snapshot across goals and demos.
        restart = self.ended or (self.time is not None and now < self.time - 1 and now < 15 and scores == (0, 0))
        self.time = now
        if roster == self.roster and not restart:
            return
        if restart:
            self.ended = self.drawn = False
        self.roster = roster
        self.model, self.selected = None, frozenset()
        # Losing the verified lineup ends the trial for this game. A guest
        # leaving or seats being replaced must not trigger another draw.
        if roster is None or self.drawn:
            return
        self.drawn = True
        try:
            if not (self.folder / "exhibition.enabled").is_file():
                return
            self.model = load_approved(self.folder / "exhibition.npz")
            # Draw the count first so each of the seven splits has the same
            # chance. Keep the trial snapshot even for an all-rule lineup to
            # prevent the approved-model fallback from taking those seats.
            rng = SystemRandom()
            count = rng.randint(0, len(roster))
            self.selected = frozenset(rng.sample([r[0] for r in roster], count))
        except Exception:
            self.model = None

    def receipt(self):
        if self.model is not None:
            return {"generation": self.model[0],
                    "cars": [dict(number=n, team=t, neural=pid in self.selected)
                             for pid, t, n in self.roster]}


class Approved:
    """Shared by the cars in a single driver process, under the fleet lock."""

    def __init__(self, live):
        self.live = live
        self.folder = live.path.parent / "neural"
        self.exhibition = Exhibition(self.folder)
        self.stamp = self.model = None
        self.size = None
        self.scores, self.joined = None, set()
        self.seats = {}
        self.reported = None
        self.report_at = None

    def select(self, seat, frame, size):
        # The trainer could publish between two cars' kickoff packets. Pin
        # one selection (including fallback) for all seats in the same play.
        if (self.size == size and self.scores == frame.scores and seat not in self.joined
                and frame.time >= self.started - 0.5):
            self.joined.add(seat)
            return self.selection
        self.size = size
        self.scores, self.started, self.joined = frame.scores, frame.time, {seat}
        try:
            path = self.folder / MODE_FILES[size]
            try:
                stat = path.stat()
            except FileNotFoundError:
                # A pre-upgrade global approval already passed all modes.
                path = self.folder / "approved.npz"
                stat = path.stat()
            stamp = path, stat.st_ino, stat.st_mtime_ns, stat.st_size
            if stamp != self.stamp:
                model = load_approved(path)
                self.model, self.stamp = model, stamp
            self.selection = self.model
        except Exception:
            # A missing or unreadable optional export always leaves this play
            # to the existing driver. Try again at the next safe boundary.
            self.selection = None
        return self.selection

    def report(self, seat, generation, now):
        if generation is None:
            self.seats.pop(seat, None)
        else:
            self.seats[seat] = (seat.size if seat.trial is None else None, generation)
        generations = set(self.seats.values())
        current = next(iter(generations)) if len(generations) == 1 else (None, None)
        if (self.report_at is not None and self.reported == current
                and -0.5 <= now - self.report_at < 1):
            return
        self.report_at, self.reported = now, current
        if self.live.telemetry:
            size, generation = current
            trial = self.exhibition.receipt()
            self.live.telemetry._queue(self.folder / "live.json", {
                "version": 1, "pid": os.getpid(), "generation": generation, "updated": time_ns() // 1_000_000,
                **({"size": size} if size is not None and not trial else {}),
                **({"exhibition": trial} if trial else {}),
            })


def balanced_size(cars):
    size = len(cars) // 2
    if len(cars) in (2, 4, 6) and all(sum(c.team == t for c in cars) == size for t in (0, 1)):
        return size


class NeuralSeat:
    """One 15 Hz input history per assigned car. Hold its last command between decisions."""

    def __init__(self, live):
        if not hasattr(live, "approved"):
            live.approved = Approved(live)
        self.approved = live.approved
        self.model = self.size = None
        self.boundary = True
        self.trial = None
        self.reset()

    def reset(self, boundary=False):
        self.boundary |= boundary
        self.history = self.controls = self.due = None
        self.touched = False

    def step(self, frame, player_id=None):
        exhibition = self.approved.exhibition
        if self.trial is not exhibition.model:
            self.trial = exhibition.model
            self.reset(boundary=True)
        if self.boundary:
            self.size = balanced_size((frame.me, *frame.others))
            if self.size is None:
                self.model = None
            elif self.trial is not None:
                self.model = self.trial if player_id in exhibition.selected else None
            else:
                self.model = self.approved.select(self, frame, self.size)
            self.boundary = False
        elif self.model is not None and self.size != balanced_size((frame.me, *frame.others)):
            # A player can join mid-play. Never run weights for the wrong
            # lineup, even for a held command between two inference ticks.
            self.model = None
            self.reset()
        if self.model is None:
            return None
        self.touched |= frame.touched
        if self.due is not None and frame.time + 0.0001 < self.due:
            return self.controls
        try:
            current = observe(replace(frame, touched=self.touched))
            previous, last = self.history or (current, current)
            action = logits(self.model[1], np.concatenate((current, previous))).argmax(-1)
            if np.any(action[5:] > 1):
                raise ValueError("Invalid button")
            self.controls = commands(action.tolist())
        except Exception:
            self.model = None
            return None
        self.history, self.touched = (last, current), False
        # Keep a stable clock despite packet jitter. Do not replay skipped decisions.
        if self.due is None or frame.time - self.due >= 1 / 15:
            self.due = frame.time
        self.due += 1 / 15
        return self.controls
