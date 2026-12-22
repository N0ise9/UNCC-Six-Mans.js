"""Learn attacking decisions from the learner's own uninterrupted plays."""
from collections import deque
from math import dist

import numpy as np

from neural_attack_starts import would_score
from neural_coordination import owns_ball
from neural_features import INPUTS, labels


def report(counts):
    metrics = ("plays", "replays", "generated", "controlled", "advanced", "received", "shots", "goals")
    return dict(rows=[dict(size=size, **{key: counts.get(f"attack_{size}_{key}", 0) for key in metrics})
                      for size in (1, 2, 3)],
                verified=counts.get("attack_verified", 0), used=counts.get("attack_used", 0))


def created(before, frame, scored):
    """Reject weak deflections and touches on an already scoring trajectory."""
    d = frame.me.direction
    speed = d * frame.velocity[1]
    if dist(before.velocity, frame.velocity) < 300:
        return False
    if not scored and (speed < 750 or 5120 - d * frame.ball[1] > 2.6 * speed
                       or not would_score(frame, 3, frame.me.team)):
        return False
    return not would_score(before, 3, frame.me.team)


def _active(path):
    if len(path) < 4:
        return False
    old, car = path[0][0], path[-1][0]
    if dist(old.pos, car.pos) < 120 or dist(old.vel, car.vel) < 90:
        return False
    # Count steering only on the ground and orientation only in flight.
    actions = [(cmd.throttle, cmd.steer, cmd.jump, cmd.boost and me.boost > 0)
               if me.grounded else (cmd.pitch, cmd.yaw, cmd.roll, cmd.boost and me.boost > 0)
               for me, cmd, _, _ in path]
    return sum(any(action) for action in actions) >= 2 and len(set(actions)) > 1


def _encode(path):
    x, y = [], []
    for car, command, now, previous in path:
        # Use only controls affecting this approach. In particular, sampled
        # pitch/roll on the floor and steering in flight are frequently noise.
        values = (dict(throttle=command.throttle, steer=command.steer, jump=command.jump)
                  if car.grounded else dict(pitch=command.pitch, yaw=command.yaw, roll=command.roll))
        if car.boost > 0:
            values["boost"] = command.boost
        x.append(np.concatenate((now, previous)))
        y.append(labels(values))
    return np.stack(x), np.asarray(y, np.int64)


class Conversion:
    """One kickoff or one short play. A later goal cannot validate an old touch."""
    def __init__(self, size):
        self.size = size
        self.paths = [deque(maxlen=10) for _ in range(size)]
        self.shot = self.release = None
        self.on_target = self.scored = False
        self.saved = set()

    def remember(self, learners, commands):
        # Capture the exact pre-action observations, including previous inputs.
        # The seat replaces these arrays at each tick rather than mutating them.
        for path, seat, cmd in zip(self.paths, learners, commands, strict=True):
            if seat.frame.kickoff or seat.frame.me.demolished:
                path.clear()
            else:
                path.append((seat.frame.me, cmd, seat.now, seat.previous))

    def step(self, tick, before, after, rival, goal, attack, rewards, examples):
        hits = [i for i, f in enumerate(after) if f.touched]
        if rival or len(hits) > 1 or goal < 0 or after[0].kickoff:
            self.shot = self.release = None
            return
        if hits:
            i = hits[0]
            prior, frame = before[i], after[i]
            # A pass needs a real release and a confirmed active reception.
            # The attack tracker verifies the intended receiver and lane.
            if (self.release and attack.helper == self.release[:2] and attack.owner == i
                    and i != self.release[0] and _active(self.paths[i])):
                self._keep("pass", self.release[2], examples)
            self.shot = self.release = None
            if not (prior.kickoff or frame.me.demolished) and _active(self.paths[i]):
                if created(prior, frame, goal > 0):
                    self.on_target = True
                    self.shot = i, tick, tuple(self.paths[i])
                elif attack.release and attack.release.tick == tick and attack.owner == i:
                    self.release = i, tick, tuple(self.paths[i])
        if self.shot:
            shooter, start, path = self.shot
            if tick - start > 45:
                self.shot = None
            elif goal > 0:
                self.scored = True
                # Include first-time shots too. Do not duplicate the bonus
                # for a buildup goal already credited by the sequence tracker.
                if "goals" not in attack.stages:
                    rewards[shooter] += .24
                self._keep("goal", path, examples)
        i = attack.owner
        if (not goal and i is not None and attack.progress and attack.streak >= 5
                and attack.helper is None and "carry" not in self.saved
                and owns_ball(after[i]) and _active(self.paths[i])):
            self._keep("carry", self.paths[i], examples)

    def _keep(self, kind, path, examples):
        if kind not in self.saved:
            self.saved.add(kind)
            examples.append((self.size, kind, *_encode(path)))

    def record(self, stats, source, attack):
        prefix = f"attack_{self.size}_"
        stats[prefix + "plays"] += 1
        stats[prefix + ("replays" if source == "replay" else "generated")] += 1
        for metric in ("controlled", "advanced"):
            stats[prefix + metric] += int(metric in attack.stages)
        stats[prefix + "received"] += int("received" in attack.team)
        stats[prefix + "shots"] += int(self.on_target)
        stats[prefix + "goals"] += int(self.scored)


class Examples:
    """Bound each mode and outcome. No failed shots or opponent inputs."""
    def __init__(self):
        self.banks = {}

    def extend(self, paths):
        for size, kind, x, y in paths:
            key = size, kind
            if key not in self.banks:
                self.banks[key] = deque(maxlen=32)
            self.banks[key].append((x, y))

    def sample(self, n, rng, actor):
        if n <= 0 or sum(map(len, self.banks.values())) < 8:
            return None
        import torch
        # Stratify by mode and outcome without duplicating a decision when
        # an uncommon bank runs out. Empty rows carry zero imitation weight.
        groups = [[(x[i], y[i]) for x, y in bank for i in range(len(x))]
                  for bank in self.banks.values()]
        for group in groups:
            rng.shuffle(group)
        rng.shuffle(groups)
        chosen = []
        while groups and len(chosen) < n:
            for group in groups:
                chosen.append(group.pop())
                if len(chosen) == n:
                    break
            groups = [group for group in groups if group]
        xs, ys = map(np.stack, zip(*chosen))
        with torch.inference_mode():
            predicted = actor.action_logits(torch.from_numpy(xs)).argmax(-1).numpy()
        ys[ys == predicted] = -1
        x = np.zeros((n, INPUTS), np.float32)
        y = np.full((n, 8), -1, np.int64)
        ids = rng.sample(range(n), len(chosen))
        x[ids], y[ids] = xs, ys
        return x, y
