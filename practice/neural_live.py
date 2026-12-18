"""Run approved models or an opt-in all-bot exhibition without a training runtime."""
import os
from dataclasses import replace
from io import BytesIO
from math import prod
from random import SystemRandom
from time import time_ns
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from neural_features import INPUTS, LEGACY_WIDTH, VERSION, commands, expand_inputs, observe


# Match neural_model.Agent, including unused training heads. No unrecognized
# tensors, compressed members, pickles or allocations from unchecked shapes.
SHAPES = {"version": (), "generation": (), "prior": (8, 3)}
for _prefix, _shape in (
        ("trunk.0", (256, INPUTS)), ("trunk.1", (256,)), ("trunk.3", (192, 256)),
        ("trunk.5", (128, 192)), ("actor", (24, 128)), ("value", (1, 128)), ("future", (9, 128))):
    SHAPES[_prefix + ".weight"] = _shape
    SHAPES[_prefix + ".bias"] = _shape[:1]


def load_approved(path):
    with path.open("rb") as file:
        raw = file.read(800_001)
    if not 0 < len(raw) <= 800_000:
        raise ValueError("Invalid controller size")
    weights = {}
    with ZipFile(BytesIO(raw)) as archive:
        if sorted(archive.namelist()) != sorted(key + ".npy" for key in SHAPES):
            raise ValueError("Invalid controller tensors")
        for key, shape in SHAPES.items():
            if key == "trunk.0.weight" and int(weights["version"]) == 1:
                shape = (256, 2 * LEGACY_WIDTH)
            dtype = np.dtype(np.float32 if shape else np.int64)
            size = prod(shape) * dtype.itemsize
            member = archive.getinfo(key + ".npy")
            if (member.compress_type != ZIP_STORED or member.compress_size != member.file_size
                    or not size < member.file_size <= size + 512):
                raise ValueError("Invalid tensor size")
            data = BytesIO(archive.read(member))
            if np.lib.format.read_magic(data) != (1, 0):
                raise ValueError("Unexpected tensor format")
            dims, _, kind = np.lib.format.read_array_header_1_0(data, max_header_size=512)
            if dims != shape or kind != dtype or data.tell() + size != member.file_size:
                raise ValueError("Invalid controller tensor")
            data.seek(0)
            tensor = np.load(data, allow_pickle=False, max_header_size=512)
            if not np.isfinite(tensor).all():
                raise ValueError("Nonfinite controller tensor")
            weights[key] = tensor
    generation = int(weights.pop("generation"))
    version = int(weights.pop("version"))
    if version not in (1, VERSION) or not 1 <= generation < 2**53:
        raise ValueError("Invalid controller version")
    if version == 1:
        weights["trunk.0.weight"] = expand_inputs(weights["trunk.0.weight"])
    return generation, weights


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
        result = linear("actor", x).reshape(8, 3) + weights["prior"]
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

    def configure(self, roster, now, scores):
        # Each ID and side is verified against the live custom-bot config by
        # the caller. Keep the draw and the snapshot across goals and demos.
        restart = self.time is not None and now < self.time - 1 and now < 15 and scores == (0, 0)
        self.time = now
        if roster == self.roster and not restart:
            return
        self.roster = roster
        self.model, self.selected = None, frozenset()
        if roster is None:
            return
        try:
            if not (self.folder / "exhibition.enabled").is_file():
                return
            self.model = load_approved(self.folder / "exhibition.npz")
            self.selected = frozenset(SystemRandom().sample([r[0] for r in roster], 3))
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
        self.path = self.folder / "approved.npz"
        self.exhibition = Exhibition(self.folder)
        self.stamp = self.model = None
        self.scores, self.joined = None, set()
        self.seats = {}
        self.reported = None
        self.report_at = None

    def select(self, seat, frame):
        # The trainer could publish between two cars' kickoff packets. Pin
        # one selection (including fallback) for all seats in the same play.
        if self.scores == frame.scores and seat not in self.joined and frame.time >= self.started - 0.5:
            self.joined.add(seat)
            return self.selection
        self.scores, self.started, self.joined = frame.scores, frame.time, {seat}
        try:
            stat = self.path.stat()
            stamp = stat.st_ino, stat.st_mtime_ns, stat.st_size
            if stamp != self.stamp:
                model = load_approved(self.path)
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
            self.seats[seat] = generation
        generations = set(self.seats.values())
        current = next(iter(generations)) if len(generations) == 1 else None
        if (self.report_at is not None and self.reported == current
                and -0.5 <= now - self.report_at < 1):
            return
        self.report_at, self.reported = now, current
        if self.live.telemetry:
            trial = self.exhibition.receipt()
            self.live.telemetry._queue(self.folder / "live.json", {
                "version": 1, "pid": os.getpid(), "generation": current, "updated": time_ns() // 1_000_000,
                **({"exhibition": trial} if trial else {}),
            })


class NeuralSeat:
    """One 15 Hz input history per assigned car. Hold its last command between decisions."""

    def __init__(self, live):
        if not hasattr(live, "approved"):
            live.approved = Approved(live)
        self.approved = live.approved
        self.model = None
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
            if self.trial is not None:
                self.model = self.trial if player_id in exhibition.selected else None
            else:
                self.model = self.approved.select(self, frame)
            self.boundary = False
        if self.model is None:
            return None
        cars = (frame.me, *frame.others)
        if len(cars) not in (2, 4, 6) or any(sum(c.team == t for c in cars) != len(cars)//2 for t in (0, 1)):
            self.model = None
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
