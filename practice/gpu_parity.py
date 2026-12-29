"""Compare the raw driver's CPU and batched observations on identical field states.

Each RocketSim start is replayed with colors swapped. Only actual CPU frames
and executed inputs enter the two encoders. No native GPU physics, movement
selector, training, promotion or checkpoint writes. Rates are per car decision,
not match results. Sampling rates are expectations on those same fixed states.
"""
import argparse
from collections import Counter
from functools import lru_cache
from io import BytesIO
import json
from math import cos, sin
from pathlib import Path
from random import Random
from unittest.mock import patch

if __name__ == "__main__":
    import os
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import torch

from gpu_actor import Actor
from gpu_observations import History, PADS, observe, spawn_role
import gpu_validate as probe


@lru_cache(maxsize=8)
def _pad_order(layout):
    """Pad centers can differ by two units between simulation backends."""
    if len(layout) != len(PADS):
        raise ValueError("Expected the complete Soccar pad layout")
    order = []
    for i, (x, y) in enumerate(PADS):
        dist, index = min(((u-x)**2 + (v-y)**2, j) for j, (u, v, big) in enumerate(layout)
                          if bool(big) == (i >= 28))
        if dist > 9 or index in order:
            raise ValueError("Cannot uniquely match the CPU pad layout")
        order.append(index)
    return order


def _car(f):
    car = f.me
    cp, sp = cos(car.pitch), sin(car.pitch)
    cy, sy = cos(car.yaw), sin(car.yaw)
    cr, sr = cos(car.roll), sin(car.roll)
    return (*car.pos, *car.vel, *car.angular, cp*cy, cp*sy, sp,
            -cr*sp*cy-sr*sy, -cr*sp*sy+sr*cy, cp*cr, car.boost, car.grounded,
            f.flip_available, car.demolished)


def _window(teams, size, seed, start, seconds):
    # The reference loop visits all blue seats, then all orange seats.
    # Capture before each command. Record the previous *executed* inputs,
    # including any sub-tick throttle changes from the brake implementation.
    n, ticks = 2*size, seconds*probe.MOTOR_HZ
    rows = np.empty((ticks, n, Actor.inputs+28), dtype=np.float32)
    field = np.empty((ticks, 47), dtype=np.float32)
    count = 0

    class Capture(probe.Adapter):
        def prepare(self, frame, assignment, proposal):
            nonlocal count
            x = super().prepare(frame, assignment, proposal)
            t, i = divmod(count, n)
            if frame.me.team != i // size:
                raise RuntimeError("Unexpected reference seat order")
            if not i:
                order = _pad_order(tuple(pad[:3] for pad in frame.pads))
                field[t] = (*frame.ball, *frame.velocity, *frame.spin,
                            *(frame.pads[j][3] for j in order),
                            *frame.scores, frame.remaining, frame.kickoff)
            rows[t, i, :28] = (*_car(frame), *probe._values(self.previous), frame.touched)
            rows[t, i, 28:] = x
            count += 1
            return x

    with patch.object(probe, "Adapter", Capture):
        probe._window(*teams, size, seed, start, seconds)
    if not count or count % n:
        raise RuntimeError("Incomplete reference observations")
    return rows, field, count // n


def _encode(windows, device):
    """One independent history per window. Exclude padding after early goals."""
    rows, fields, lengths = zip(*windows)
    stop = max(lengths)

    def batch(arrays):
        for a, length in zip(arrays, lengths):
            a[length:stop] = a[length-1]
        return torch.as_tensor(np.stack([a[:stop] for a in arrays], axis=1), device=device)

    rows, fields = batch(rows), batch(fields)
    history = History(rows[0, ..., :19])
    opening = spawn_role(rows[0, ..., :19])
    gpu = []
    for r, f in zip(rows, fields):
        gpu.append(observe(r[..., :19], f[:, :9], f[:, 9:43], r[..., 19:27],
                           scores=f[:, 43:45], remaining=f[:, 45], touched=r[..., 27],
                           kickoff=f[:, 46].bool(), opening=opening, history=history))
    valid = torch.arange(stop, device=device)[:, None] < torch.tensor(lengths, device=device)
    cpu = rows[..., 28:][valid].reshape(-1, Actor.inputs)
    return cpu, torch.stack(gpu)[valid].reshape(-1, Actor.inputs)


def _drift(before, after):
    delta = (after-before).abs()
    return dict(meanSteeringDelta=delta[:, 1].sum(), steeringOver025Pct=(delta[:, 1] > .25).sum(),
                buttonMismatchPct=delta[:, 5:].any(-1).sum(), jumpMismatchPct=delta[:, 5].sum(),
                boostMismatchPct=delta[:, 6].sum(), slideMismatchPct=delta[:, 7].sum())


def _sampling(actor, x, scale):
    actor.set_exploration(scale)
    _, buttons = actor._distribution(actor.model(x))
    p = buttons.probs
    return dict(expectedButtonMismatchPct=(1.-torch.maximum(p, 1.-p).prod(-1)).sum(),
                expectedJumpPct=p[:, 0].sum(), expectedBoostPct=p[:, 1].sum(),
                expectedSlidePct=p[:, 2].sum())


def _load(path, device):
    snapshot = torch.load(BytesIO(Path(path).read_bytes()), map_location="cpu", weights_only=True)
    actor = Actor(snapshot["generation"], device, None)
    actor.model.load_state_dict(snapshot["model"], strict=True)
    return actor, snapshot.get("gpuUpdates", 0)


@torch.no_grad()
def evaluate(candidate, parent, *, seeds=12, seconds=7, seed=3602791, team_size=3, device=None):
    if not 1 <= seeds <= 1000 or not 1 <= seconds <= 300 or team_size not in (1, 2, 3):
        raise ValueError("Expected 1–1000 seed pairs, 1–300 seconds and 1–3 cars per team")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    child, updates = _load(candidate, device)
    frozen, _ = _load(parent, device)
    teams = child.driver.export(), frozen.driver.export()
    rng = Random(seed)
    totals = {}
    count = 0
    # Keep both observation tensors bounded even for long sweeps.
    per_batch = max(1, 16384 // (seconds * probe.MOTOR_HZ * team_size * 4))
    for batch in range(0, seeds, per_batch):
        windows = []
        for i in range(batch, min(batch+per_batch, seeds)):
            number, start = rng.getrandbits(32), probe.STARTS[i % len(probe.STARTS)]
            for pair in (teams, teams[::-1]):
                windows.append(_window(pair, team_size, number, start, seconds))
        cpu, gpu = _encode(windows, device)
        if not (cpu.isfinite().all() & gpu.isfinite().all()).item():
            raise ValueError("Invalid reference or batched observation")
        count += len(cpu)
        pc, pg = frozen.actions(cpu), frozen.actions(gpu)
        cc, cg = child.actions(cpu), child.actions(gpu)
        for name, values in (
            ("observations", dict(rankMismatchPct=(cpu[:, 26] != gpu[:, 26]).sum())),
            ("parentAdapter", _drift(pc, pg)), ("candidateAdapter", _drift(cc, cg)),
            ("weightChangeCpu", _drift(pc, cc)), ("weightChangeBatched", _drift(pg, cg)),
            ("candidateScale1", _sampling(child, gpu, 1.)),
            ("candidateScale04", _sampling(child, gpu, .4)),
        ):
            totals.setdefault(name, Counter()).update(values)
    metrics = {name: {key: round(value.item() * (100 if key.endswith("Pct") else 1) / count, 6)
                      for key, value in group.items()} for name, group in totals.items()}
    return dict(candidateGeneration=child.generation, parentGeneration=frozen.generation,
                gpuUpdates=updates, windows=seeds*2, secondsPerWindow=seconds, seed=seed,
                device=str(device), teamSize=team_size, decisions=count, **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--seconds", type=int, default=7)
    parser.add_argument("--seed", type=int, default=3602791)
    parser.add_argument("--team-size", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    torch.set_num_threads(1)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
