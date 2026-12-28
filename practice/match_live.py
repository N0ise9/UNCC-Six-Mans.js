"""CPU-only Phase 2 policy for local RLBot seats. Training never reads live inputs."""
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from math import cos, sin
import os
from pathlib import Path
import tempfile
from threading import Lock
from time import monotonic
from zipfile import BadZipFile

import numpy as np

from match_execution import AXES, MOTION
from match_plans import PLAN_WIDTH
from match_policy import BASE_WIDTH, CONTEXT_WIDTH, HIDDEN, N, goal_lane
from match_rotation import Rotation, SIGNALS
from match_routes import ROUTE_WIDTH
from match_touch import WIDTH as TOUCH_WIDTH
from policy import publish_checkpoint, save_snapshot
from simulation import brake_ticks


SHAPES = ((HIDDEN, BASE_WIDTH), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,),
          (N+1, HIDDEN), (N+1,), (HIDDEN, CONTEXT_WIDTH),
          (AXES, HIDDEN+N+PLAN_WIDTH), (AXES,), (HIDDEN, SIGNALS),
          (HIDDEN, PLAN_WIDTH), (HIDDEN, ROUTE_WIDTH), (AXES, MOTION), (1, TOUCH_WIDTH))
FILE = "player.npz"


def enabled(home):
    return (home/"academy/enabled").is_file() and (home/"match/enabled").is_file()


def _validate(weights):
    if (len(weights) != len(SHAPES) or
            any(w.shape != shape or w.dtype != np.float32 or not np.isfinite(w).all()
                for w, shape in zip(weights, SHAPES))):
        raise ValueError("Invalid Phase 2 policy")


def publish(folder, report, weights):
    """Publish only after saving the checkpoint. No optimizer, examples or torch objects."""
    _validate(weights)
    a = report["academy"]
    header = np.asarray((1, report["generation"], a["run"], a["generation"], a["count"]), np.int64)
    handle = tempfile.NamedTemporaryFile(dir=folder, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            np.savez(handle, *weights, header=header)
            handle.flush()
        publish_checkpoint(temp, folder/FILE)
    finally:
        temp.unlink(missing_ok=True)


@lru_cache(maxsize=2)
def _read(home, stamp, academy_stamp):
    from match_skills import Skills
    # Release the Windows file handle before decoding to avoid blocking a save.
    with np.load(BytesIO((home/"match"/FILE).read_bytes()), allow_pickle=False) as saved:
        header = saved["header"]
        if (header.shape != (5,) or header.dtype != np.int64 or header[0] != 1
                or header[1] < 0 or header[4] != N or len(saved.files) != len(SHAPES)+1):
            raise ValueError("Invalid Phase 2 snapshot")
        weights = tuple(saved[f"arr_{i}"] for i in range(len(SHAPES)))
    _validate(weights)
    motors = Skills(home/"academy", export=home/"match/skills").rows
    if int(motors["run"][0]) != header[2] or int(motors["generation"][-1]) != header[3]:
        raise ValueError("Phase 2 snapshot and Academy do not match")
    for w in weights:
        w.flags.writeable = False
    return int(header[1]), weights


def load(home):
    if not enabled(home):
        raise ValueError("Match mode is not enabled")
    return _read(home, (home/"match"/FILE).stat().st_mtime_ns,
                 (home/"academy/status.json").stat().st_mtime_ns)


def available(home):
    try:
        return load(home)[0]
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError):
        return None


class Session:
    """A single immutable player snapshot shared by all seats for one match."""
    def __init__(self, home):
        self.home = home
        self.generation, self.weights = load(home)
        self.lock = Lock()
        self.next_report = 0.
        self.ended = False
        self.latest = -1.

    def observe(self, now, ended=False):
        if ended:
            if now >= self.latest-.5:
                self.ended = True
            return
        if self.ended or now < self.latest-2.:
            # A rematch can reuse the same connections. Goals and ordinary
            # roster changes must never swap the weights midway through a play.
            if available(self.home) is not None:
                self.generation, self.weights = load(self.home)
            self.ended = False
            self.next_report = 0.
        self.latest = now
        clock = monotonic()
        if clock >= self.next_report:
            self.next_report = clock+3
            try:
                save_snapshot(self.home/"match/playing.json",
                              dict(version=1, pid=os.getpid(), updatedAt=datetime.now(timezone.utc).isoformat(),
                                   generation=self.generation))
            except OSError:
                pass  # The local status display must never interrupt control.


class Driver:
    """One independent history and controller. Packet order need not alternate teams."""
    def __init__(self, session):
        from match_rollout import Seat
        self.seat = Seat(session.home, session.weights, None)
        self.roles = Rotation()
        self.counts, self.skills = Counter(), Counter()
        self.reset()

    def reset(self, same_game=False):
        self.seat.clear()
        if not same_game:
            self.seat.motor.reset()
        self.roles.clear()
        self.next_tick = self.last_tick = None
        self.touch = False
        self.remainder = 0.
        self.last = None

    def step(self, f):
        me = f.me
        tick = round(120*f.time)
        self.touch |= f.touched
        if self.last_tick == tick:
            return self.last
        self.last_tick = tick
        if self.next_tick is None or tick >= self.next_tick or self.seat.was_kickoff != f.kickoff:
            if self.next_tick is None or self.seat.was_kickoff != f.kickoff:
                self.next_tick = tick+8
            else:
                self.next_tick += 8*((tick-self.next_tick)//8+1)
            frame = replace(f, touched=self.touch)
            self.touch = False
            assignment = None
            if any(c.team == me.team for c in frame.others):
                roles, _ = self.roles.observe(frame, goal_lane(frame, 1-me.team), self.counts)
                assignment = roles.get(me.id)
            action = self.seat.drive(frame, self.counts, self.skills, assignment)
        else:
            action = self.seat.motor.refine(replace(f, touched=self.touch))

        if me.grounded and not (action.boost or action.jump or action.handbrake):
            forward = ((me.vel[0]*cos(me.yaw)+me.vel[1]*sin(me.yaw))*cos(me.pitch)
                       + me.vel[2]*sin(me.pitch))
            ticks, self.remainder = brake_ticks(action.throttle, forward, self.remainder, window=1)
            if not ticks:
                action = replace(action, throttle=0.)
        else:
            self.remainder = 0.
        self.last = action
        return action
