"""Counterfactual ground races from free play. No live control overrides."""
from collections import deque
from copy import deepcopy
from dataclasses import replace
from math import atan2, cos, hypot, remainder, sin, tau

import numpy as np

from arena import Controls
from neural_branches import fork
from neural_coordination import owns_ball
from neural_features import INPUTS
from neural_intercept import intercepts


def opportunity(frame):
    """Consider only a loose, reachable ball with no teammate already committed."""
    me = frame.me
    if (frame.kickoff or frame.touched or me.demolished or not me.grounded or me.pos[2] > 40
            or owns_ball(frame) or any(not c.demolished and c.team == me.team and
                hypot(c.pos[0]-frame.ball[0], c.pos[1]-frame.ball[1]) < 340 for c in frame.others)):
        return False
    race = intercepts(frame)
    hit = race[me.id]
    x, y, z = hit.point
    dx, dy = x-me.pos[0], y-me.pos[1]
    gap = hypot(dx, dy)
    if (not .35 <= hit.time <= 1.85 or not 550 <= gap < 3600 or z > 185 or
            abs(x) > 3870 or abs(y) > 4740 or dy*me.direction < .04*gap
            or cos(me.yaw)*dx + sin(me.yaw)*dy < .30*gap):
        return False
    for other in race.values():
        if other.car.team == me.team:
            if other.car.id != me.id and other.time < hit.time + (.18 if other.car.grounded else .36):
                return False
        elif other.time < hit.time - .28:
            return False
    return True


def approach(frame, burn, offset):
    """Lead a moving ball, straighten before full speed and avoid a late swerve."""
    me = frame.me
    hit = intercepts(frame)[me.id]
    x, y, _ = hit.point
    dx, dy = x-me.pos[0], y-me.pos[1]
    gap = hypot(dx, dy)
    # Approach slightly behind the ball on a second line when a direct
    # run risks a sideways hit. Taper this adjustment as the gap closes.
    dx += offset * max(-1., min(1., x/1800)) * min(1., gap/600)
    dy -= offset * me.direction * min(1., gap/600)
    turn = remainder(atan2(dy, dx)-me.yaw, tau)
    error = turn - .085 * me.angular[2]
    steer = float((error > .085) - (error < -.085))
    boost = (burn and abs(turn) < .24 and gap > 260 and me.boost > 0 and hypot(*me.vel) < 2220)
    return Controls(throttle=1., steer=steer, boost=boost)


class Pursuit:
    """One pending attempt per field. Record only the first learner to a loose ball."""
    def __init__(self):
        self.saved = self.scratch = None
        self.pending = False
        self.lessons = []

    def begin(self, sim, seat, stats):
        if self.pending or not opportunity(seat.frame):
            return
        self.slot, self.frame = seat.slot, seat.frame
        self.source = fork(sim, self.saved)
        self.saved = self.source._arena
        self.history = deepcopy(seat.history)
        self.now, self.last, self.previous = seat.now, seat.last, seat.previous
        self.controls = []
        self.first = None
        self.pending = True
        stats["pursuit_cases"] += 1

    def _coasts_to_ball(self):
        """Exclude a contact already guaranteed by the car's momentum."""
        sim = fork(self.source, self.scratch)
        self.scratch = sim._arena
        for original in self.controls[:self.first + 1]:
            inputs = original.copy()
            inputs[self.slot] = Controls()
            goal = sim.step_neural(*inputs)
            if sim.frame(self.slot).touched:
                return True
            if goal or any(f.touched for f in sim._frames):
                break
        return False

    def _trial(self, threat, burn, offset):
        sim = fork(self.source, self.scratch)
        self.scratch = sim._arena
        slot = self.slot
        d = self.frame.me.direction
        path = []
        contact = None
        # The other cars repeat their original inputs. Their positions and
        # contacts still come from physics, never a teleport or future cue.
        for tick, original in enumerate(self.controls):
            frame = self.frame if not tick else replace(sim.neural_frame(
                slot, max(0., self.frame.remaining - tick/15)), scores=self.frame.scores)
            if contact is None:
                if tick + 2 >= self.first or not frame.me.grounded or frame.me.pos[2] > 42:
                    return None
                cmd = approach(frame, burn, offset)
                path.append((frame, cmd))
            else:
                cmd = Controls(throttle=1.)
            inputs = original.copy()
            inputs[slot] = cmd
            goal = sim.step_neural(*inputs)
            after = sim.frame(slot)
            if (after.me.demolished or sim._cars[slot].get_state().car_contact_cooldown_timer > 0
                    or after.scores[1-slot%2] or threat(after, -d) > .08
                    or any(f.touched for i, f in enumerate(sim._frames) if i != slot)):
                return None
            if contact is None and after.touched:
                if (tick < 4 or not after.me.grounded or after.ball[2] > 200
                        or d*after.velocity[1] < 710 or d*(after.velocity[1]-frame.velocity[1]) < 360):
                    return None
                contact, origin = tick, after.ball[1]
            if contact is not None and (goal or tick-contact >= 7):
                if goal or (after.ball[1]-origin)*d > 290:
                    return path
                return None
            if goal:
                return None
        return None

    def observe(self, sim, controls, done, stats, threat):
        if not self.pending:
            return
        self.controls.append(list(controls))
        if self.first is None:
            hits = [i for i, frame in enumerate(sim._frames) if frame.touched]
            if hits:
                self.first = len(self.controls)-1
                if self.first < 7 or any(i%2 == self.slot%2 for i in hits):
                    self.pending = False
                    return
        if not done and len(self.controls) < 35 and (
                self.first is None or len(self.controls) < self.first + 6):
            return
        self.pending = False
        if self.first is None or sim.frame(self.slot).scores[self.slot%2]:
            return
        stats["pursuit_attempts"] += 1
        for offset in (0., 125.):
            fast = self._trial(threat, True, offset)
            economical = self._trial(threat, False, offset) if (
                not fast or any(cmd.boost for _, cmd in fast)) else fast
            path = economical or fast
            if path is None:
                continue
            if self._coasts_to_ball():
                return
            # Require the same winning line twice, including follow-through.
            repeat = self._trial(threat, not economical, offset)
            if not repeat or [c for _, c in path] != [c for _, c in repeat]:
                continue
            now, last, previous = self.now, self.last, self.previous
            x, y = [], []
            for i, (frame, cmd) in enumerate(path):
                if i:
                    previous, last = last, now
                    now = self.history.observe(frame, path[i-1][1])
                x.append(np.concatenate((now, previous)))
                # No jump/air labels from a ground-only comparison. Teach
                # boost only while available and needed on the winning path.
                fuel = int(cmd.boost) if frame.me.boost > 0 else -1
                y.append((2, int(cmd.steer)+1, -1, -1, -1, -1, fuel, 0))
            self.lessons.append((np.stack(x), np.asarray(y, dtype=np.int64)))
            stats["pursuit_verified"] += 1
            stats["pursuit_powered"] += int(economical is None)
            stats["pursuit_frames"] += len(x)
            return


class Races:
    """Balance turns with the often missed decision to straighten out."""
    def __init__(self):
        self.paths = deque(maxlen=160)

    def sample(self, n, rng):
        if n <= 0 or len(self.paths) < 8:
            return None
        straight, turns = [], []
        for x, y in self.paths:
            for i, target in enumerate(y):
                (straight if target[1] == 1 else turns).append((x[i], target))
        rng.shuffle(straight)
        rng.shuffle(turns)
        split = max(n//2, n-len(turns))
        batch = straight[:split] + turns[:n-min(split, len(straight))]
        inputs = np.zeros((n, INPUTS), np.float32)
        targets = np.full((n, 8), -1, np.int64)
        for slot, (x, y) in zip(rng.sample(range(n), n), batch):
            inputs[slot], targets[slot] = x, y
        return inputs, targets
