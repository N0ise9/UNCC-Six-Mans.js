"""Revisit actual team goals against. Only teach recoveries that change the result."""
from collections import deque
from copy import deepcopy
from dataclasses import replace
from math import dist

import numpy as np

from arena import Controls
from controller import _ground
from neural_branches import fork
from neural_features import CHANNELS, commands, labels
from neural_intercept import intercepts
from neural_pressure import read_play
from neural_trials import _on_target


def defend(frame, challenge):
    """Protect the angle to the likely contact, then step out for a reachable block."""
    car, d = frame.me, frame.me.direction
    race = intercepts(frame)
    hit = race[car.id]
    rival = min((h for h in race.values() if h.car.team != car.team),
                key=lambda h: h.time, default=None)
    reading = read_play(frame, race)
    incoming = frame.velocity[1]*d < -450
    if (hit.time < (1.9 if challenge else 1.15) and hit.point[2] < 190 and
            (incoming or not rival or hit.time <= rival.time + .12)):
        target = hit.point
        action = "challenge"
    elif reading.cover and reading.time < 1.35:
        target = reading.cover
        action = "cover"
    else:
        if rival and rival.time < 1.3 and reading.margin < .15:
            x, y, _ = rival.point
        else:
            t = min(.85, rival.time if rival else .85)
            x, y = (frame.ball[i]+t*frame.velocity[i] for i in (0, 1))
        depth = min(2250., max(255., (5120+y*d)*.34))
        lateral = x*depth/max(1700., 5120+y*d)
        target = max(-790., min(790., lateral)), d*(depth-5120), 17.
        action = "cover"
    proposal = _ground(car, target, action, 2150)
    # Match the neural driver's discrete steering and throttle even in trials.
    return commands(labels({name: getattr(proposal, name) for name in CHANNELS}))


class Cover:
    """Short rolling snapshots of the last defender. Never intervene in the match."""
    def __init__(self):
        self.scratch = None
        self.lessons = []
        self.history = deque(maxlen=42)
        self.starts = deque(maxlen=4)
        self.reset()

    def reset(self):
        self.history.clear()
        self.starts.clear()
        self.tick = 0
        self.last_attack = -1

    def begin(self, sim, seats):
        if self.tick % 10:
            return
        # A keeper facing a shot can be both deepest and first to the
        # interception. The rotational "last" may be recovering upfield.
        live = [s for s in seats if not s.frame.me.demolished]
        if not live:
            return
        seat = min(live, key=lambda s: s.frame.me.pos[1]*s.frame.me.direction)
        if seat.frame.me.direction*seat.frame.me.pos[1] > -2600:
            seat = next((s for s in live if s.role == "last"), None)
            if seat is None:
                return
        f = seat.frame
        if (f.kickoff or not f.me.grounded or f.me.pos[2] > 40 or seat.history.jump > 0
                or f.me.direction*f.ball[1] > 1750 or dist(f.me.pos, f.ball) < 430):
            return
        scratch = self.starts[0][1]._arena if len(self.starts) == self.starts.maxlen else None
        self.starts.append((self.tick, fork(sim, scratch), seat.slot, f, deepcopy(seat.history),
                            seat.now, seat.last, seat.previous))

    def _run(self, start, moves, strategy):
        _, source, slot, first, *_ = start
        sim = fork(source, self.scratch)
        self.scratch = sim._arena
        d = first.me.direction
        side = slot % 2
        path, touch = [], None
        for t, actions in enumerate(moves):
            controls = list(actions)
            if strategy == "coast":
                controls[slot] = Controls()
            elif strategy != "original":
                if touch is None:
                    frame = first if not t else replace(
                        sim.neural_frame(slot, max(0., first.remaining - t/15)), scores=first.scores)
                    if frame.me.demolished or not frame.me.grounded or frame.me.pos[2] > 45:
                        return None
                    controls[slot] = defend(frame, strategy == "step")
                    path.append((frame, controls[slot]))
                else:
                    controls[slot] = Controls(throttle=1.)
            goal = sim.step_neural(*controls)
            after = sim.frame(slot)
            if strategy in ("original", "coast"):
                if goal:
                    return bool(after.scores[1-side])
                continue
            if goal or after.me.demolished or sim._cars[slot].get_state().car_contact_cooldown_timer > 0:
                return None
            if touch is None and after.touched:
                if t < 3 or dist(frame.velocity, after.velocity) < 380:
                    return None
                touch = t
            if touch is not None and any(f.touched for i, f in enumerate(sim._frames) if i != slot):
                return None
        # The original scoring instant must pass without a goal or a rebound
        # on target. A delay, lucky bump or a teammate's save earns no labels.
        if touch is None:
            return None
        # A save on the line can happen milliseconds before the original
        # whistle. Hold the last inputs for at most 0.4s to test its rebound.
        for _ in range(6 - (len(moves)-1-touch)):
            controls[slot] = Controls(throttle=1.)
            if (sim.step_neural(*controls) or sim.frame(slot).me.demolished
                    or sim._cars[slot].get_state().car_contact_cooldown_timer > 0
                    or any(f.touched for i, f in enumerate(sim._frames) if i != slot)):
                return None
        final = sim.neural_frame(1-side)
        if (final.velocity[1]*d < 350 and abs(final.ball[0]) < 1650) or _on_target(final):
            return None
        return path

    def observe(self, sim, controls, team, goal, stats):
        self.history.append(tuple(controls))
        if any(f.touched for f in sim._frames[1-team::2]):
            self.last_attack = self.tick
        self.tick += 1
        if not goal or not sim.frame(team).scores[1-team]:
            return
        stats["position_conceded"] += 1
        starts = [s for s in self.starts if 10 <= self.tick-s[0] <= len(self.history)]
        if not starts:
            return
        stats["position_retried"] += 1
        # Prefer anticipating the shot over a late reaction. Limit work per
        # concession and never use the observed shot to steer the new driver.
        starts.sort(key=lambda s: (s[0] > self.last_attack, abs(self.tick-s[0]-27)))
        for start in starts[:2]:
            moves = list(self.history)[-(self.tick-start[0]):]
            for strategy in ("guard", "step"):
                route = self._run(start, moves, strategy)
                if not route:
                    continue
                if not self._run(start, moves, "original") or not self._run(start, moves, "coast"):
                    break
                _, _, _, _, memory, now, last, previous = start
                rows, actions = [], []
                for i, (frame, command) in enumerate(route):
                    if i:
                        previous, last = last, now
                        now = memory.observe(frame, route[i-1][1])
                    rows.append(np.concatenate((now, previous)))
                    actions.append((int(command.throttle)+1, int(command.steer)+1, -1, -1, -1, -1,
                                    int(command.boost) if frame.me.boost else -1, int(command.handbrake)))
                self.lessons.append((np.stack(rows), np.asarray(actions, dtype=np.int64)))
                stats["position_rescued"] += 1
                stats["position_early"] += int(start[0] <= self.last_attack)
                stats["position_frames"] += len(rows)
                return
