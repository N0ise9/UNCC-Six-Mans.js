"""Opt-in, anonymous telemetry from one Norm seat on a local LAN field."""
from collections import deque
from json import dumps
from os import replace
from pathlib import Path
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from time import monotonic, time_ns


def _window(frame):
    # Exactly the same 120 Hz packet boundary as Driver.step. Rounding a
    # packet straight to 15 Hz can put late packets in the next decision.
    return round(120*frame.time)//8


def _sizes(frame):
    teams = [frame.me.team, *(c.team for c in frame.others)]
    return teams.count(0), teams.count(1)


def _publish_trace(path, payload):
    # The next decision replaces this disposable preview. Never spend the
    # shared writer's checkpoint retry budget on a busy dashboard reader.
    data = dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        replace(temporary, path)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise


class LanBrain:
    """The shared Session lock serializes offers. Its writer owns the history."""

    def __init__(self, home, writer):
        self.folder = home/"match"
        self.writer = writer
        self.until = self.last = 0.
        self.seat = self.pending = self.play = None
        self.tick = self.previous = -1
        self.history = deque(maxlen=6)
        self.observer = None
        self.league = None

    def refresh(self):
        # Called by the existing background heartbeat, never by the driver.
        try:
            marker = (self.folder/"brain-watch").lstat()
            # Avoid a sub-microsecond negative age when Windows reports the
            # same freshly written timestamp rounded differently as floats.
            age = (time_ns()-marker.st_mtime_ns)/1e9
            self.until = monotonic()+10.-age if S_ISREG(marker.st_mode) and 0. <= age < 10. else 0.
        except OSError:
            self.until = 0.
        if not self.until:
            self.history.clear()
            self.observer = None

    def wants(self, frame):
        now = monotonic()
        if now >= self.until or self.pending is not None and not self.pending.done():
            return False
        # Keep the first responding Norm until its packets stop. Never
        # interleave teammates' decisions as if one car were making them.
        if self.seat is not None and now-self.last < 1.:
            if self.seat != frame.me.id or _window(frame) == self.tick:
                return False
        blue, orange = _sizes(frame)
        return 1 <= blue <= 3 and 1 <= orange <= 3 and blue+orange == 1+len(frame.others)

    def offer(self, play, weights, generation, frame, observation, command, move=None):
        self.seat, self.last, self.tick = frame.me.id, monotonic(), _window(frame)
        captured = time_ns()//1_000_000
        try:
            self.pending = self.writer.submit(
                self._publish, self.last, captured, self.tick, play, weights, generation, frame, observation,
                command, move, self.league)
        except RuntimeError:
            pass  # The writer may have shut down between packets.

    def _publish(self, at, captured, tick, play, weights, generation, frame, observation, command,
                 move=None, league=None):
        now = monotonic()
        if now >= self.until or now-at >= 1.:
            return
        try:
            from match_brain import decision, snapshot
            # Driver resets issue a fresh play token for model, roster and
            # kickoff changes. The token and game IDs never leave this process.
            if self.play is not play or not 0 < tick-self.previous <= 15:
                self.history.clear()
            row = decision(weights, observation, frame, command, tick, move=move)
            # Only the autonomous large policy emits a full network trace.
            # This optional second inference never runs on the control path.
            if "network" in row and not frame.me.demolished:
                try:
                    if self.observer is None:
                        from league_shadow_lan import Observer
                        self.observer = Observer(self.folder)
                    shadow = self.observer.frame(observation, weights.motion_history, command, frame.me.team)
                    if isinstance(shadow, dict):
                        dumps(shadow, allow_nan=False)
                        row["shadow"] = shadow
                except Exception:
                    pass  # Retain the regular Brain stream even if the observer failed.
                if monotonic() >= min(self.until, at+1.):
                    return
            self.play, self.previous = play, tick
            self.history.append(row)
            sizes = _sizes(frame)
            payload = snapshot("lan", weights, generation, "LAN", frame.me.team, max(sizes), list(self.history))
            if league:
                payload["lanDriver"], payload["lanUpdate"] = league
            if sizes[0] != sizes[1]:
                payload["teamSizes"] = sizes
            payload["updated"] = captured
            _publish_trace(self.folder/"brain-lan.json", payload)
        except (OSError, ValueError, TypeError, IndexError, ArithmeticError):
            self.history.clear()  # A missing sample must not delay the player.
