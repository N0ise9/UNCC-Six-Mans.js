"""Select short examples from the visible play of a full-speed sparring team.

The actor receives the scene and history as they stood before its command.
Only this observer uses the later ball flight to decide which rows to keep.
"""
from collections import Counter
from math import dist, hypot

from match_context import Context
from match_outcomes import Outcomes, controlled
from match_policy import INDEX, goal_lane, read
from match_rotation import Rotation


# Reserve space for rare decisive plays even during a long dribble or a
# pad-heavy match. A seat can have at most one label per sampled decision.
LIMITS = {"boost": 12, "pressure": 24, "control": 16, "pass": 8, "save": 12, "shot": 24}


class Demonstrations:
    def __init__(self, side):
        self.side = side
        self.capture = None
        self.selected = {}
        self.counts = Counter()
        self.last_tick = None
        self._reset()

    def _reset(self):
        self.outcomes = Outcomes(self.side)
        self.rotation = Rotation()
        self.history = {}
        self.executed = {}
        self.rows = {}
        self.releases = {}
        self.pending = None
        self.opening = -1

    def _keep(self, slot, tick, kind, skills, pad=None):
        row = self.rows.get((slot, tick))
        if not row or self.counts[kind] >= LIMITS[kind]:
            return
        frame, context, action, assignment, last = row
        if pad is not None:
            key = skills[0]   # Final encoder checks this exact pickup route.
        else:
            obs = read(frame, context=context, assignment=assignment, last=last)
            key = next((s for s in skills if obs.bias[INDEX[s]] > -100), None)
            if obs.role or not key:
                return
        # Prefer a verified pass or shot to a generic pressure label.
        nearby = [(slot, t) for t in range(tick-2, tick+3) if (slot, t) in self.selected]
        if nearby and (kind in ("boost", "pressure") or
                       any(self.selected[k][2] not in ("boost", "pressure") for k in nearby)):
            return
        for near in nearby:
            self.counts[self.selected.pop(near)[2]] -= 1
        self.selected[slot, tick] = frame, key, kind, context, action, assignment, last, pad
        self.counts[kind] += 1

    def _sequence(self, slot, tick, kind, pace=0.):
        """One focal action, plus a few earlier decisions on the same play."""
        if (slot, tick) not in self.rows:
            return
        if self.capture is not None:
            self.capture.select(slot, tick)
        for back in (0, 4, 9, 16):
            row = self.rows.get((slot, tick-back))
            if not row:
                continue
            f, _, command, *_ = row
            if kind == "shot":
                ground = "power_shot" if pace >= 2200. else "ground"
                keys = ("aerial", "fast_aerial", ground)
            elif kind == "pass":
                keys = ("pass_play",)
            elif kind == "save":
                keys = ("low_boost_save", "save", "fast_aerial")
            elif kind == "control":
                keys = ("air_dribble", "catch", "ground_dribble", "control")
            else:
                # The car, not just the incoming ball, must have closed on
                # the first touch. Do not teach a late desperate lunge.
                event = self.rows[slot, tick][0]
                if not back or (dist(f.me.pos, event.ball)-dist(event.me.pos, event.ball) < 180
                                or not (command.boost or command.throttle > .2 or command.jump)):
                    continue
                run = "speed" if command.boost else "pathing"
                keys = ("fast_aerial", "aerial", "challenge", run, "pathing")
            self._keep(slot, tick-back, kind, keys)

    def _pickup(self, slot, tick, f, a):
        if f.me.boost >= 35 or a.me.boost-f.me.boost < 7 or not f.me.grounded:
            return
        # Match the increase to a real pad on this path. Exclude spawns,
        # abandoning the play and grabs beside an undefended net.
        if goal_lane(f, 1-self.side):
            return
        for x, y, big, wait in f.pads:
            if wait > 1/15. or hypot(x-a.me.pos[0], y-a.me.pos[1]) > 260:
                continue
            if big != (a.me.boost-f.me.boost > 15):
                continue
            for back in (4, 9):
                row = self.rows.get((slot, tick-back))
                if not row:
                    continue
                start = row[0].me.pos
                rotating_back = (big and row[3] and row[3].rank and
                                 (a.me.pos[1]-start[1])*a.me.direction < -250.)
                if (hypot(x-start[0], y-start[1]) >= 380 and
                        (rotating_back or dist(start, f.ball)-dist(a.me.pos, f.ball) > 240)):
                    self._keep(slot, tick-back, "boost", ("boost",) if big else ("small_pads",), (x, y))
            break

    def step(self, tick, frames, after, controls, executed=None):
        """Observe one completed 15 Hz interval. Indices alternate Blue and Orange."""
        us, them = self.side, 1-self.side
        first, end = frames[us], after[us]
        if self.last_tick is not None and tick != self.last_tick+1:
            self._reset()
        self.last_tick = tick
        if any(f.me.demolished != a.me.demolished for f, a in zip(frames, after)):
            self._reset()
            return
        if first.kickoff:
            if self.rows:
                self._reset()
            self.opening = tick+2
            return
        if tick <= self.opening and hypot(*first.ball[:2]) < 350:
            return
        roles = {}
        if len(frames) > 2:
            roles, _ = self.rotation.observe(first, goal_lane(first, them), Counter())
        # Each raw state is computed immediately, with only the last command.
        # Never reconstruct history using frames after the selected decision.
        for i in range(us, len(frames), 2):
            f, a = frames[i], after[i]
            slot = i//2
            self.rows.pop((slot, tick-64), None)
            if f.me.demolished or a.me.demolished:
                continue
            prev = self.rows.get((slot, tick-1))
            if slot not in self.history:
                self.history[slot] = Context()
            context = self.history[slot].observe(f, self.executed.get(slot) if prev else None)
            self.executed[slot] = (controls if executed is None else executed)[i]
            self.rows[slot, tick] = f, context, controls[i], roles.get(f.me.id), prev[0] if prev else None
            self._pickup(slot, tick, f, a)
        self.releases.pop(tick-64, None)
        ours = [i for i, a in enumerate(after[us::2]) if a.touched]
        theirs = any(a.touched for a in after[them::2])
        if ours and len(ours) == 1 and not theirs:
            self.releases[tick] = ours[0]

        def received(receiver, release):
            if release in self.releases:
                self._sequence(self.releases[release], release, "pass")

        # Share the learner's shot, save, controlled carry and pass checks.
        prev = self.outcomes.prev
        was_resolved = prev and prev.resolved
        was_held = prev and prev.retained
        events = Counter()
        self.outcomes.step(frames, after, ("play",)*(len(frames)//2), tick, events, receive=received)
        if prev and not was_resolved and prev.resolved:
            if events["shots"] and prev.shot:
                self._sequence(prev.slot, prev.tick, "shot", hypot(*prev.velocity))
            if events["saves"] and prev.save:
                self._sequence(prev.slot, prev.tick, "save")
        if prev and not was_held and prev.retained:
            self._sequence(prev.slot, prev.tick, "control")
        elif (prev and events["retained"] and ours == [prev.slot] and not theirs
              and controlled(after[2*prev.slot+us])):
            self._sequence(prev.slot, prev.last, "control")
        if events["shots"] and end.scores[us] and tick in self.releases:
            self._sequence(ours[0], tick, "shot", hypot(*end.velocity))

        # A won race needs both a nearby opponent and a useful result.
        # Wait for separation or a carry rather than paying for the tap.
        if theirs or ours or end.scores[them]:
            self.pending = None
        if self.pending:
            slot, start, y = self.pending
            if tick-start >= 5:
                a = after[2*slot+us]
                if (a.me.direction*(a.ball[1]-y) > 250 and
                        (controlled(a) or a.velocity[1]*a.me.direction > 500)):
                    self._sequence(slot, start, "pressure")
                self.pending = None
        hit = self.outcomes.prev
        if hit and hit.tick == tick and hit.launched and not hit.save:
            if any(not rival.me.demolished and dist(rival.me.pos, first.ball) < 1350
                   for rival in frames[them::2]):
                self.pending = hit.slot, tick, hit.point[1]
        if any(end.scores):
            self._reset()

    def finish(self):
        """Return (scene, skill, outcome, context, command, rotation, prior scene, pad)."""
        return list(self.selected.values())
