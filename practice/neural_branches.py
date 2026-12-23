"""Try an earlier airborne challenge on a copy of a training play."""
from copy import copy, deepcopy
from dataclasses import replace
from math import atan2, ceil, cos, dist, hypot, remainder, sin, tau

import numpy as np
import RocketSim as rs

from arena import Controls
from neural_aerial_teacher import Flight, _CLIMBS, capped
from neural_features import CHANNELS, labels
from neural_intercept import _flight, _drive


HIGH, UPPER = 1000, 1300
LONGEST = max(_CLIMBS) / 15


def fork(source, scratch=None):
    """Reuse collision geometry. No pad, touch or input buffer may alias the live field."""
    sim = copy(source)
    # Some training resets recreate the cars to clear suspension state.
    # RocketSim can only reuse a world with the same car identities.
    if (scratch is None or scratch is source._arena
            or {c.id for c in scratch.get_cars()} != {c.id for c in source._cars}):
        scratch = source._arena.clone()
    else:
        source._arena.clone_into(scratch)
    # clone_into can leave the target's previous wheel impulses. Refresh
    # the suspension with the source pose and inputs, then rewind the
    # scratch field so no extra tick enters the trial or its history.
    for car in scratch.get_cars():
        car.set_controls(car.get_state().last_controls)
    scratch.step(1)
    source._arena.clone_into(scratch)
    sim._arena = scratch
    sim._cars = [sim._arena.get_car_from_id(c.id) for c in source._cars]
    sim._inputs = [rs.CarControls() for c in sim._cars]
    sim._last_contact = source._last_contact.copy()
    sim.opening_hits = copy(source.opening_hits)
    sim._pad_tick = sim._pad_layout = None
    return sim


def _climb(options, point, t, gap, turn, speed, fuel):
    """Estimate the tradeoff between initial steering, forward run and lift."""
    for wait in (0, 2, 4, 6, 8, 10):
        start = wait / 15
        age = t - start
        if age < 1.08:
            break
        if turn > .22 + .095 * wait:
            continue
        launch_speed = min(2300., speed + start * (990 + .65 * max(0., 1400 - speed)))
        remaining = gap - _drive(speed, start, fuel) - launch_speed * age
        for pitch, run, height, acceleration, vertical in _CLIMBS[round(age * 15)]:
            if pitch < 3:
                continue
            short, rise = capped(remaining - run, height, launch_speed + acceleration, vertical)
            error = hypot(short - 130, point[2] - rise - 80)
            if error < 160:
                cost = error + 60 * t
                key = wait, pitch
                if key not in options or options[key][0] > cost:
                    options[key] = cost, Flight(t, point, wait, pitch)


def proposals(frame):
    """Use the ball forecast available at the decision, including rising bounces.

    A short burn or a neutral second jump can be enough. Estimate time and
    height loosely here, then test actual travel and contacts in RocketSim.
    """
    me = frame.me
    if (frame.kickoff or frame.touched or me.demolished or not me.grounded or me.pos[2] > 35
            or (frame.ball[2] < 210 and frame.velocity[2] < 320)):
        return ()
    speed = me.vel[0] * cos(me.yaw) + me.vel[1] * sin(me.yaw)
    if speed < -50:
        return ()
    options = {}
    fuel = me.boost * .03
    # Only extend a forecast for a sustained climb. A short coast at the
    # end is allowed, but no speculative boost pickup is needed to launch.
    horizon = max(1.33, min(LONGEST, fuel + .2))
    for t, point, _ in _flight(frame.ball, frame.velocity, ()):
        if t > horizon:
            break
        x, y, z = point
        if t < .39 or z < (HIGH if t > 1.33 else 270) or abs(x) > 3880 or abs(y) > 4850:
            continue
        dx, dy = x - me.pos[0], y - me.pos[1]
        gap = hypot(dx, dy)
        if gap < 250 or dy * me.direction < .08 * gap:
            continue
        turn = abs(remainder(atan2(dy, dx) - me.yaw, tau))
        if turn > min(.65, .18 + .54 * t):
            continue
        if t > 1.33:
            # The ground estimate below rejects steep climbs where most
            # of the available boost goes into gaining altitude.
            if hypot(gap, z - me.pos[2]) <= 2300 * t + 180:
                _climb(options, point, t, gap, turn, max(0., speed), fuel)
            continue
        error = gap - 100 - _drive(max(0, speed), t, fuel)
        if error > 220 or error < -620:
            continue
        # Give the car time to turn while it still has wheel contact.
        for wait in (0, 2, 4, 6, 8, 10):
            age = t - wait / 15
            if age < .39 or turn > .22 + .095 * wait:
                continue
            height = 17 + 566 * age - 29 - 325 * age**2 + 292 * (age - 4/15)
            burn = min(max(0, fuel - (wait + 3) / 15), age - .2)
            available = 991 * burn * (age - .2 - .5 * burn)
            for pitch, tilt in ((0, 0.), (2, .4), (3, .78), (4, 1.16)):
                if pitch and available < 12:
                    continue
                dz = z - 45 - height - sin(tilt) * available
                if abs(dz) > 170:
                    continue
                cost = abs(dz) + .45 * abs(error + (1 - cos(tilt)) * available) + 60 * t
                key = wait, pitch
                if key not in options or options[key][0] > cost:
                    options[key] = cost, Flight(t, point, wait, pitch)
    return [flight for _, flight in sorted(options.values(), key=lambda pair: pair[0])[:5]]


class Review:
    """Replay the other cars' real commands. Only the challenging seat changes."""
    def __init__(self):
        self.saved = self.scratch = None
        self.pending = False
        self.lessons = []

    def begin(self, sim, seat, stats):
        if self.pending:
            return
        choices = proposals(seat.frame)
        if not choices:
            return
        self.slot = seat.slot
        self.frame = seat.frame
        self.choices = choices
        # Keep the normal 25 decisions for short races. Longer climbs need
        # room for the actual contact and eight follow-through decisions.
        self.limit = max(25, max((ceil(15 * f.eta) + 9 for f in choices if f.target[2] >= HIGH), default=0))
        self.source = fork(sim, self.saved)
        self.saved = self.source._arena
        self.history = deepcopy(seat.history)
        self.now, self.last, self.previous = seat.now, seat.last, seat.previous
        self.controls = []
        self.first = None
        self.pending = True
        stats["branch_cases"] += 1

    def _trial(self, flight, threat, low_until=None):
        sim = fork(self.source, self.scratch)
        self.scratch = sim._arena
        slot, side = self.slot, self.slot % 2
        direction = self.frame.me.direction
        frames = []
        contact = None
        launched = boosted = False
        for tick, actual in enumerate(self.controls):
            prior = sim.frame(slot)
            command = flight.action(prior, tick)
            if low_until is not None:
                # Pursue the same target with the same available boost on the floor.
                command = replace(flight, launch=100).action(prior, tick)
            elif contact is None:
                frame = self.frame if tick == 0 else replace(sim.neural_frame(
                    slot, max(0., self.frame.remaining - tick / 15)), scores=self.frame.scores)
                frames.append((frame, command))
            else:
                command = Controls(throttle=1.)
            inputs = actual.copy()
            inputs[slot] = command
            goal = sim.step_neural(*inputs)
            after = sim.frame(slot)
            if low_until is not None:
                if goal or any(f.touched for f in sim._frames):
                    return False
                if tick >= low_until:
                    return True
                continue
            if (after.me.demolished or after.scores[1-side] or threat(after, -direction) > .08
                    or any(f.touched for j, f in enumerate(sim._frames) if j != slot)
                    or sim._cars[slot].get_state().car_contact_cooldown_timer > 0):
                return None
            launched |= prior.me.grounded and command.jump and not after.me.grounded
            boosted |= not prior.me.grounded and command.boost and prior.me.boost > 0
            if contact is None and after.touched:
                # Both samples bracketing the touch must clear the threshold.
                # A high target that falls before impact earns no high credit.
                height = min(prior.ball[2], after.ball[2])
                high = height >= HIGH
                if (not launched or after.me.grounded or after.me.pos[2] <= 250 or tick < flight.launch + 5
                        or dist(prior.velocity, after.velocity) < 230
                        or (high and not boosted)
                        or after.velocity[1] * direction < (600 if high else 350)
                        or (after.velocity[1] - prior.velocity[1]) * direction < (300 if high else 170)):
                    return None
                contact = tick
                origin = after.ball[1]
            if contact is not None and (goal or tick >= contact + (8 if high else 5)):
                if goal or (after.ball[1] - origin) * direction > (305 if high else 155):
                    return contact, frames, height
                return None
            if goal:
                return None
        return None

    def observe(self, sim, controls, done, stats, threat):
        if not self.pending:
            return
        self.controls.append(list(controls))
        touched = [i for i, frame in enumerate(sim._frames) if frame.touched]
        if touched and self.first is None:
            self.first = len(self.controls) - 1, touched
        if not done and len(self.controls) < self.limit:
            return
        self.pending = False
        first, touches = self.first or (len(self.controls), ())
        if (first < 8 or any(i % 2 == self.slot % 2 for i in touches)
                or sim.frame(self.slot).scores[self.slot % 2]):
            return
        stats["branch_attempts"] += 1
        for flight in self.choices:
            result = self._trial(flight, threat)
            if not result:
                continue
            contact, frames, height = result
            if contact + 2 >= first or not self._trial(flight, threat, contact + 2):
                continue
            if height >= HIGH:
                # A long, marginal flight can be sensitive to a tiny change
                # at takeoff. Confirm the same controls after the ground retry.
                repeat = self._trial(flight, threat)
                if (not repeat or repeat[0] != contact or repeat[2] < HIGH
                        or any(a != b for (_, a), (_, b) in zip(frames, repeat[1], strict=True))):
                    continue
                height = min(height, repeat[2])
            # Rebuild only the successful path, keeping the real history and
            # scores up to the fork. Future actions never enter the observations.
            now, last, previous = self.now, self.last, self.previous
            x, y = [], []
            for tick, (frame, action) in enumerate(frames):
                if tick:
                    previous, last = last, now
                    now = self.history.observe(frame, frames[tick - 1][1])
                x.append(np.concatenate((now, previous)))
                target = labels({k: getattr(action, k) for k in CHANNELS})
                if frame.me.boost <= 0:
                    target[6] = -1
                if not frame.me.grounded:
                    target[1] = target[7] = -1
                y.append(target)
            self.lessons.append((np.stack(x), np.asarray(y, dtype=np.int64)))
            stats["branch_verified"] += 1
            stats["branch_high"] += int(height >= HIGH)
            stats["branch_upper"] += int(height >= UPPER)
            stats["branch_frames"] += len(x)
            return
