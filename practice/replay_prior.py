"""Optional, bounded replay evidence. Only the background learner reads the database."""
from collections import deque
from hashlib import sha256
import json
from math import hypot, isfinite

from arena import Frame
from decisions import context
from movement import forecast
from policy import HOME

REPLAYS = HOME / "replays.json"
PAIRS = {"onBall": {"control", "strike"}, "pressure": {"challenge", "shadow"},
         "teammatePush": {"cover", "support"}, "support": {"cover", "support"}}


class ReplayBook:
    """Share one immutable snapshot across a simulation and its evaluation."""

    def __init__(self, path=REPLAYS):
        self.path = path
        self.stamp = None
        self.digest = None
        self.data = {}
        self.refresh()

    def refresh(self):
        try:
            info = self.path.stat()
            stamp = (info.st_ino, info.st_mtime_ns, info.st_size)
            if self.stamp == stamp or info.st_size > 2_000_000:
                return
            raw = self.path.read_bytes()
            if len(raw) > 2_000_000:
                return
            data = json.loads(raw.decode("utf-8"))
            if (not isinstance(data, dict) or data.get("version") != 1 or
                    not isinstance(data.get("models"), dict)):
                return
            for size in ("1", "2", "3"):
                mode = data["models"][size]
                if not all(isinstance(mode[k], dict) for k in ("motion", "tactics", "metrics")):
                    return
                for key, delta in mode["motion"].items():
                    if (not key.isdecimal() or not isinstance(delta, list) or len(delta) != 2
                            or any(type(v) is not int for v in delta) or hypot(*delta) > 400):
                        return
                for key, row in mode["tactics"].items():
                    win, other, bonus = row
                    if (len(key.split("/")) != 8 or PAIRS[key.split("/")[1]] != {win, other} or
                            not isfinite(bonus) or not 0 < bonus <= 0.14):
                        return
            # Fingerprint exactly the bytes that passed validation, even if the
            # learner replaces the file while we're reading it.
            self.data, self.stamp, self.digest = data, stamp, sha256(raw).hexdigest()
        except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
            # A missing or broken optional snapshot must never stop driving.
            return


class ReplayReader:
    def __init__(self, book: ReplayBook):
        self.book = book
        self.recent = deque(maxlen=160)

    def track(self, frame: Frame):
        if (frame.kickoff or any(p.demolished for p in frame.others) or
                self.recent and frame.time > self.recent[-1].time + 0.15):
            self.recent.clear()
        if not frame.kickoff:
            self.recent.append(frame)
            while len(self.recent) > 1 and self.recent[1].time <= frame.time - 0.5:
                self.recent.popleft()

    def read(self, frame: Frame):
        size = 1 + sum(c.team == frame.me.team for c in frame.others)
        mode = self.book.data.get("models", {}).get(str(size))
        if not mode or frame.kickoff or len(frame.others) != size * 2 - 1:
            return frame, None
        adjusted = forecast(frame, mode["motion"])
        # Classify the observed situation, never one predicted by the model.
        key = context(self.recent[0], frame) if self.recent else None
        return adjusted, mode["tactics"].get(key)
