"""Anonymous LAN input audit. No opponent inputs, player IDs or training labels."""
from collections import Counter, deque
from math import cos, dist, hypot, sin
from time import time_ns

from match_brain_lan import _publish_trace


FILE = "lan-diagnostics.json"
PREVIOUS = "lan-diagnostics.previous.json"
LIMIT = 24  # Retain totals for the whole match, only recent individual jumps.
CHANNELS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")


def _command(c):
    return c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump, c.boost, c.handbrake


def _direction(press):
    # Only an observed dodge can be classified. A nose-up aerial command
    # or a requested jump is insufficient evidence of a backflip.
    if press is None:
        return "unknown"
    pitch, yaw, roll = press["controls"][2:5]
    # Same effective longitudinal/lateral split as league_second_jump.
    side = abs(yaw+roll)
    if max(abs(pitch), side) < .1 or abs(pitch)+abs(yaw)+abs(roll) < .5:
        return "unknown"
    if abs(pitch) <= side:
        return "side"
    return "backward" if pitch > 0 else "forward"


class _Jump:
    """Observe each stream independently. A request need not reach the car."""
    def __init__(self):
        self.down = self.release = self.press = None

    def update(self, tick, command):
        if command is None:
            self.down = self.release = self.press = None
            return False
        down = command[5]
        edge = self.down is False and down
        if edge:
            self.press = dict(tick=tick, controls=command,
                              releaseTicks=tick-self.release if self.release is not None else None)
        elif self.down and not down:
            self.release = tick
        self.down = down
        return edge

    def recent(self, tick):
        return self.press if self.press is not None and tick-self.press["tick"] <= 8 else None


class _Seat:
    def __init__(self):
        self.play = self.last = self.decision = self.sent = None
        self.counts, self.mismatch = Counter(), [0]*8
        self.gaps, self.holds, self.physics = [0]*9, [0]*9, [0]*9
        self.events = deque(maxlen=LIMIT)
        self.speed = 0.
        self.total_ns = self.max_ns = 0

    def record(self, driver, frame, player, command, number, response_ns):
        tick = round(frame.time*120)
        counts, me = self.counts, frame.me
        gap = tick-self.last if self.last is not None else 0
        if self.play is not driver.trace_play or not 0 <= gap <= 60:
            # Never infer a jump, missed packet or outcome across a goal,
            # a roster change, a respawn, or a pause.
            self.play = driver.trace_play
            self.requested, self.reported = _Jump(), _Jump()
            self.pending = self.decision = self.sent = None
            self.index, self.team = me.id, me.team
            gap = 0
        elif not gap:
            counts["duplicates"] += 1
            return
        actual = getattr(player, "last_input", None)
        reported = _command(actual) if actual is not None else None
        dodge, double = player.has_dodged, player.has_double_jumped
        if self.reported.update(tick, reported):
            counts["reportedPresses"] += 1
        # Includes waiting for the shared session lock. The game's response
        # to our command is observed separately via last_input.
        self.total_ns += response_ns
        self.max_ns = max(self.max_ns, response_ns)
        if response_ns*120 > 1_000_000_000:
            counts["overBudget"] += 1
        if frame.touched:
            counts["touches"] += 1
        counts["packets"] += 1
        if driver.decision is not None:
            counts[driver.decision] += 1
            if self.decision is not None:
                held = tick-self.decision
                self.holds[min(9, held)-1] += 1
                counts["maxHoldTicks"] = max(counts["maxHoldTicks"], held)
            self.decision = tick
        if gap:
            # Frame numbers count real physics ticks. The driver schedules
            # by game time, which can differ under slow motion.
            physical = (number-self.number) % (1 << 32)
            if physical:
                self.physics[min(physical, 9)-1] += 1
            self.gaps[min(gap, 9)-1] += 1
            counts["maxGapTicks"] = max(counts["maxGapTicks"], gap)
            counts["activeTicks"] += gap
            self.speed += hypot(*self.before.vel)*gap
            # The packet precedes the new output. Compare with the last
            # request, not the one we are about to submit. Disagreement
            # may reflect input latency or quantization, not packet loss.
            if reported is not None:
                counts["compared"] += 1
                for i, (a, b) in enumerate(zip(reported, self.sent)):
                    if abs(a-b) > .02:
                        self.mismatch[i] += 1
            if self.pending is not None:
                self.touched |= frame.touched
                elapsed = tick-self.pending["tick"]
                if elapsed >= 60:
                    after = dict(ticks=elapsed, velocity=me.vel, speed=hypot(*me.vel),
                                 ballDistance=dist(me.pos, frame.ball), touched=self.touched)
                    # Replace rather than mutate an event queued for writing.
                    self.events[-1] = dict(self.pending, after=after)
                    self.pending = None
            if (dodge and not self.dodge) or (double and not self.double):
                press = self.reported.recent(tick)
                kind = "dodge" if dodge and not self.dodge else "doubleJump"
                direction = _direction(press) if kind == "dodge" else None
                counts[kind] += 1
                if direction:
                    counts[direction] += 1
                before = self.before
                delta = ((me.vel[0]-before.vel[0])*cos(before.yaw)
                         + (me.vel[1]-before.vel[1])*sin(before.yaw))
                self.pending = dict(tick=tick, car=me.id, team=me.team, kind=kind, direction=direction, gapTicks=gap,
                                    physicsGap=physical or None,
                                    requestedPress=self.requested.recent(tick), reportedPress=press,
                                    previousRequest=self.sent, reported=reported,
                                    kickoff=frame.kickoff, velocityBefore=before.vel, velocity=me.vel,
                                    forwardDelta=delta, speedBefore=hypot(*before.vel),
                                    ballDistance=dist(me.pos, frame.ball), after=None)
                self.events.append(self.pending)
                self.touched = frame.touched
        self.last, self.before, self.dodge, self.double = tick, me, dodge, double
        self.number = number
        self.sent = _command(command)
        if self.requested.update(tick, self.sent):
            counts["requestedPresses"] += 1

    def snapshot(self, slot):
        return dict(slot=slot, car=self.index, team=self.team, tick=self.last, counts=dict(self.counts),
                    meanSpeed=self.speed/self.counts["activeTicks"] if self.counts["activeTicks"] else None,
                    meanResponseMs=self.total_ns/self.counts["packets"]/1e6, maxResponseMs=self.max_ns/1e6,
                    packetGaps=self.gaps.copy(), decisionGaps=self.holds.copy(), physicsGaps=self.physics.copy(),
                    inputDifferences=self.mismatch.copy(), events=list(self.events))


class Diagnostics:
    """Session lock owns the counters. Only the single status writer touches disk."""
    def __init__(self, home, writer):
        self.folder, self.writer = home/"match", writer
        self.seats = {}
        self.receipt = self.published = None

    def record(self, driver, frame, player, command, number, response_ns):
        try:
            if not self.seats:
                s = driver.session
                self.header = dict(version=1, match=str(time_ns()), generation=s.generation,
                                   controlMode=s.control_mode, controlUpdates=s.updates,
                                   foundationGeneration=s.foundation,
                                   architecture=getattr(getattr(s.actor, "design", None), "name", None),
                                   channels=CHANNELS, tickRate=120, gapBins=(1, 2, 3, 4, 5, 6, 7, 8, "9+"))
            slot = driver.seat_phase
            if slot not in self.seats:
                self.seats[slot] = _Seat()
            self.seats[slot].record(driver, frame, player, command, number, response_ns)
        except (AttributeError, ArithmeticError, ValueError, TypeError, IndexError):
            # A missing/invalid telemetry field must never cost a control.
            self.seats.pop(driver.seat_phase, None)

    def flush(self, *, end=False, final=False):
        if not self.seats or (not (end or final) and self.receipt is not None and not self.receipt.done()):
            return
        payload = dict(self.header, updated=time_ns()//1_000_000, ended=end,
                       seats=[seat.snapshot(i) for i, seat in sorted(self.seats.items())])
        if end:
            self.seats.clear()
        try:
            self.receipt = self.writer.submit(self._save, payload)
        except RuntimeError:
            pass  # Status executor already shut down.

    def _save(self, payload):
        path = self.folder/FILE
        try:
            if payload["match"] != self.published:
                if path.is_file():
                    path.replace(self.folder/PREVIOUS)
                self.published = payload["match"]
            _publish_trace(path, payload)
        except (OSError, ValueError, TypeError):
            pass  # Busy or missing status folder. Retry on the next heartbeat.
