"""CPU-only Phase 2 policy for local RLBot seats. No live action labels."""
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
import json
from math import copysign, cos, sin
import os
from pathlib import Path
import tempfile
from threading import Lock
from time import monotonic
from zipfile import BadZipFile

import numpy as np

from match_execution import AXES, MOTION
from match_controls import LEAGUE_MODES
from match_freedom import Direct
from match_forecast import forecast
from match_brain_lan import LanBrain
from match_lan_diagnostics import Diagnostics
from match_lan_experience import Recorder
from match_plans import PLAN_WIDTH
from match_policy import BASE_WIDTH, CONTEXT_WIDTH, HIDDEN, N, goal_lane
from match_rotation import Rotation, SIGNALS
from match_routes import ROUTE_WIDTH
from match_touch import WIDTH as TOUCH_WIDTH
from policy import publish_checkpoint, save_snapshot
from simulation import _fractional_brake, brake_ticks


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
    from match_controls import selection
    try:
        generation = load(home)[0]
        mode = selection(home/"match")
        if mode in LEAGUE_MODES:
            from league_live import load as league_player
            base, update, _ = league_player(home, generation, learner=mode == "league")
            return base+update
        return generation
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError, ImportError):
        return None


class TeamPlan:
    """Coalesce per-seat packets into the same 15 Hz role decision as in practice."""
    def __init__(self):
        self.rotation = Rotation()
        self.boundary = self.window = None
        self.roles = {}

    def assign(self, frame, window, roster, counts):
        # A demolition can land between two clients in the same window.
        # A removed leader is absent from the next car's intercept table.
        out = tuple(sorted(c.id for c in frame.others if c.team == frame.me.team and c.demolished))
        boundary = roster, frame.scores, frame.kickoff, out
        if boundary != self.boundary or self.window is None or not -1 <= window-self.window <= 7:
            self.rotation.clear()
            self.boundary, self.window = boundary, None
        if self.window is None or window > self.window:
            self.roles, _ = self.rotation.observe(frame, goal_lane(frame, 1-frame.me.team), counts)
            self.window = window
        return self.roles.get(frame.me.id)


class Session:
    """A single immutable player snapshot shared by all seats for one match."""
    def __init__(self, home, writer=None):
        self.home = home
        self.writer = writer
        self.experience = Recorder(home, writer) if writer is not None else None
        self.brain = LanBrain(home, writer) if writer is not None else None
        self.diagnostics = Diagnostics(home, writer) if writer is not None else None
        self.receipt = None
        self.plans = (TeamPlan(), TeamPlan())
        self.unavailable = False
        self._select()
        self.lock = Lock()
        self.next_report = 0.
        self.ended = False
        self.latest = -1.
        self.played = 0.
        self._base_ms = None
        self._saved_ms = 0

    def _select(self):
        from match_controls import lineup
        (self.generation, self.weights, self.actor, self.control_mode,
         self.updates, self.foundation) = lineup(self.home, *load(self.home))
        if self.brain is not None:
            self.brain.league = (self.control_mode, self.updates) if self.control_mode in LEAGUE_MODES else None

    def observe(self, now, ended=False):
        if ended:
            if not self.ended and now >= self.latest-.5:
                self.ended = True
                if self.diagnostics is not None:
                    self.diagnostics.flush(end=True)
                self.flush_playtime()
            return
        # A client may be launched before an empty lobby fills. Refresh at
        # the first real packet too, so it cannot inherit a stale champion.
        from match_controls import selection
        if (self.ended or now < self.latest-2. or
                self.latest < 0 and (self.control_mode in LEAGUE_MODES or selection(self.home/"match") in LEAGUE_MODES)):
            if self.diagnostics is not None:
                self.diagnostics.flush(end=True)
            # A rematch can reuse the same connections. Goals and ordinary
            # roster changes must never swap the weights midway through a play.
            try:
                self._select()
                self.unavailable = False
            except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError, ImportError):
                # Keep the legacy behavior for other modes. Never drive a
                # new match with a stale champion or an unrequested learner.
                self.unavailable = (self.control_mode in LEAGUE_MODES or
                                    selection(self.home/"match") in LEAGUE_MODES)
            self.ended = False
            self.plans = (TeamPlan(), TeamPlan())
            self.next_report = 0.
        self.latest = now
        if self.unavailable:
            return
        clock = monotonic()
        if clock >= self.next_report:
            self.next_report = clock+3
            payload = dict(version=1, pid=os.getpid(), updatedAt=datetime.now(timezone.utc).isoformat(),
                           generation=self.generation, controlMode=self.control_mode,
                           controlUpdates=self.updates, foundationGeneration=self.foundation)
            if isinstance(self.actor, Direct):
                payload["autonomous"] = True
                if self.actor.design is not None:
                    payload["architecture"] = self.actor.design.name
            if self.writer is None:
                self.report(payload)
            elif self.receipt is None or self.receipt.done():
                # A disk flush cannot hold up all six RLBot clients.
                self.receipt = self.writer.submit(self.report, payload)
                if self.diagnostics is not None:
                    self.diagnostics.flush()

    def report(self, payload):
        if self.brain is not None:
            self.brain.refresh()
        self._save_playtime()
        try:
            save_snapshot(self.home/"match/playing.json", payload)
        except OSError:
            pass  # The local status display must never interrupt control.

    def flush_playtime(self):
        if self.diagnostics is not None:
            self.diagnostics.flush(final=True)
        if self.writer is None:
            self._save_playtime()
        else:
            try:
                self.writer.submit(self._save_playtime)
            except RuntimeError:
                pass  # The writer may already be shutting down.

    def _save_playtime(self):
        # The single status writer serializes periodic and final writes.
        # Keep sub-millisecond packets intact until converting the total.
        elapsed = round(self.played*1000)
        if elapsed <= self._saved_ms:
            return
        path = self.home/"match/lan-playtime.json"
        try:
            if self._base_ms is None:
                try:
                    with path.open("rb") as fp:
                        raw = fp.read(257)
                    if len(raw) > 256:
                        return
                    data = json.loads(raw)
                    base = data["activeMs"]
                    if (type(data["version"]) is not int or data["version"] != 1
                            or type(base) is not int or not 0 <= base < 2**53):
                        return
                    self._base_ms = base
                except FileNotFoundError:
                    self._base_ms = 0
            total = self._base_ms+elapsed
            if total < 2**53:
                save_snapshot(path, dict(version=1, activeMs=total))
                self._saved_ms = elapsed
        except (OSError, ValueError, TypeError, KeyError):
            pass  # Preserve unreadable totals and retry on the next heartbeat.


class Driver:
    """One independent history and controller. Packet order need not alternate teams."""
    def __init__(self, session, *, seat_phase=0):
        self.seat = None
        self.session = session
        self.seat_phase = seat_phase
        self.counts, self.skills = Counter(), Counter()
        self.reset()

    @property
    def changed(self):
        # Only Session selects a new lineup, and only on match boundaries.
        return self.weights is not self.session.weights or self.actor is not getattr(self.session, "actor", None)

    def reset(self, same_game=False):
        prior = getattr(self, "direct", None) if same_game and not self.changed else None
        self.weights = self.session.weights
        self.actor = getattr(self.session, "actor", None)
        self.autonomous = isinstance(self.actor, Direct)
        if self.autonomous:
            self.seat = None
        elif self.seat is None:
            from match_rollout import Seat
            self.seat = Seat(self.session.home, self.weights, None)
        else:
            self.seat.weights = self.weights
            self.seat.clear()
            if not same_game:
                self.seat.motor.reset()
        self.window = self.last_tick = None
        self.decision = None
        self.phase = 0
        self.was_kickoff = None
        self.touch = False
        self.remainder = 0.
        self.last = None
        self.direct = None
        self.trace_play = object()
        self.design_seat = None
        if self.actor is not None:
            from match_free_play import Adapter
            self.direct = Adapter(self.actor, None, home=getattr(self.session, "home", None),
                                  foundation=None if getattr(self.session, "control_mode", None) in LEAGUE_MODES
                                  else self.weights)
            self.direct.resume_match(prior)

    def step(self, f, roster=(), *, lan=False, bots_only=False):
        self.decision = None
        if getattr(self.session, "unavailable", False):
            from arena import Controls
            return Controls()
        if self.changed:
            self.reset()
        me = f.me
        if self.autonomous and self.actor.design is not None:
            # A respawn or substitution can happen on a refinement packet.
            # Never let the preceding seat's half-tick decision drive it.
            seat = me.id, me.team, me.demolished, f.scores
            if self.design_seat is not None and (seat != self.design_seat
                    or f.kickoff and self.was_kickoff is False):
                self.reset(same_game=seat[:2] == self.design_seat[:2])
            self.design_seat = seat
        tick = round(120*f.time)
        self.touch |= f.touched
        if self.last_tick == tick:
            return self.last
        window, within = divmod(tick, 8)
        # All seats share a lock. Spread large-network inference over the
        # physics ticks, but keep the game clock, team roles and Brain on
        # the original 15 Hz windows. Kickoffs and the first decision after
        # a reset are immediate. Ease in one tick at a time so a late seat
        # never holds its kickoff for five extra ticks on the transition.
        phase = 0
        if (self.seat_phase and lan and self.autonomous and getattr(self.actor.design, "name", None) == "large"
                and not f.kickoff and self.was_kickoff is False and window == self.window+1
                and tick-self.last_tick < 4):
            phase = min(self.seat_phase, self.phase+1)
        self.last_tick = tick
        if ((self.window != window and within >= phase)
                or (not self.autonomous and self.was_kickoff != f.kickoff)):
            self.decision = "main"
            self.window = window
            self.phase = phase
            self.was_kickoff = f.kickoff
            frame = replace(f, touched=self.touch)
            self.touch = False
            assignment = None
            if self.autonomous:
                frame = forecast(frame)
            if any(c.team == me.team for c in frame.others):
                assignment = self.session.plans[me.team].assign(frame, window, roster, self.counts)
            action = None if self.autonomous else self.seat.drive(frame, self.counts, self.skills, assignment)
            if self.direct is not None:
                # The opt-in Brain preview can follow Norm alongside people.
                # Only all-bot learner games may supply practice positions.
                viewing = (lan or bots_only) and self.session.control_mode in ("learner", *LEAGUE_MODES)
                brain = getattr(self.session, "brain", None) if viewing else None
                # Prepare exactly once. The writer receives the original observation
                # and requested command, before any fractional braking pulses.
                observe = brain is not None and brain.wants(frame)
                prepared = self.direct.prepare(frame, assignment, action) if observe else None
                action, _ = self.direct.step(frame, assignment, action, prepared=prepared,
                                             key=None if self.autonomous else self.seat.key)
                if observe:
                    actor = self.actor
                    if self.autonomous and actor.design is not None:
                        # The writer can run after the next decision. Freeze
                        # the exact window without duplicating model weights.
                        actor = replace(actor, motion_history=self.direct.weights.motion_history.copy())
                    brain.offer(self.trace_play, actor, self.session.generation, frame, prepared, action,
                                self.direct.move)
                if bots_only and self.session.control_mode == "learner" and self.session.experience is not None:
                    self.session.experience.offer(frame)
        else:
            frame = replace(f, touched=self.touch)
            action = None if self.autonomous else self.seat.motor.refine(frame)
            if self.direct is not None:
                # A late seat's midpoint can fall inside the next window.
                if tick - 8*self.window >= self.phase+4 and self.direct.fast_obs is not None:
                    self.decision = "midpoint"
                    self.direct.midpoint(frame)
                action = self.direct.refine(frame, action)

        if me.grounded and not (action.boost or action.jump or action.handbrake):
            forward = ((me.vel[0]*cos(me.yaw)+me.vel[1]*sin(me.yaw))*cos(me.pitch)
                       + me.vel[2]*sin(me.pitch))
            ticks, self.remainder = brake_ticks(action.throttle, forward, self.remainder, window=1)
            if _fractional_brake(action.throttle, forward):
                # Same brake/coast pulses as Simulation._brake_releases.
                action = replace(action, throttle=copysign(1., action.throttle) if ticks else 0.)
        else:
            self.remainder = 0.
        if self.direct is not None:
            self.direct.executed(action)
        self.last = action
        return action
