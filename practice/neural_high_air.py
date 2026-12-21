"""Learn high interceptions from missed flights. No overrides in live play."""
from collections import deque

import numpy as np
import torch

from neural_air_execution import play
from neural_air_lessons import HEIGHTS, _trial, encode_flight
from neural_examples import aerial
from neural_features import INPUTS
from neural_model import NeuralTeam
from simulation import Simulation


class _Wait:
    """Try releasing jump for one decision. All later actions come from the learner."""
    def __init__(self, actor):
        self.actor = actor
        self.row = None

    def action_logits(self, x):
        policy = self.actor.action_logits(x)
        if self.row is None and x[0, 35] == 1 and policy[0, 5].argmax() == 1:
            self.row = x[0].numpy().copy()
            policy = policy.clone()
            policy[0, 5, 0] = policy[0, 5].max() + 1
        return policy


class _Recovery(NeuralTeam):
    """Keep the learner's takeoff. Try steering from its actual airborne state."""
    def __init__(self, actor, approach, delay):
        super().__init__(actor)
        self.approach = approach
        self.steps = None
        self.delay = delay
        self.start = self.takeoff = None
        self.closed = False

    def __call__(self, frames, reset):
        frame, = frames
        tick = round(frame.time * 15)
        if self.steps is None:
            self.steps = self.approach[:tick]
        if frame.touched or (self.takeoff is not None and frame.me.grounded):
            self.closed = True
        if self.takeoff is None or tick - self.takeoff < self.delay:
            command, = super().__call__(frames, reset)
            if self.takeoff is None and command.jump and frame.me.grounded:
                self.takeoff = tick
        else:
            if self.start is None and not self.closed:
                self.start = tick
            command = aerial(frame)
        if not self.closed:
            self.steps.append((frame, command))
        return [command]


class HighAir:
    """Keep each height and team size represented even when one is much easier."""
    def __init__(self):
        self.fields = {}
        self.paths = {(z, n): deque(maxlen=16) for z in HEIGHTS for n in (1, 2, 3)}
        self.recoveries = deque(maxlen=48)
        self.delays = deque(maxlen=48)
        self.launches = deque(maxlen=48)

    @torch.inference_mode()
    def practice(self, actor, rng, counts, check):
        # Long climbs have fewer safe launch windows. Spend more attempts on
        # them but bound both generation cost and the number of stored examples.
        for _ in range(3):
            check()
            height = rng.choices(HEIGHTS, (1, 2, 3, 5))[0]
            size = rng.choices((1, 2, 3), (2, 3, 4))[0]
            slot, seed = rng.randrange(2*size), rng.getrandbits(60)
            if size not in self.fields:
                self.fields[size] = Simulation(seed, size, reference=True)
            sim = self.fields[size]
            counts["loft_attempts"] += 1
            result = _trial(sim, size, slot, seed, height=height)
            if not result:
                continue
            _, steps, scores = result
            launch = next(i for i, (f, c) in enumerate(steps) if f.me.grounded and c.jump)
            counts["loft_verified"] += 1
            counts[f"loft_{height}_verified"] += 1
            check()
            outcome = play(sim, size, NeuralTeam(actor), slot, seed, steps, launch, height=height)
            if outcome["useful"]:
                counts[f"loft_{height}_student"] += 1
                # An early jump can be exactly right. Preserve it only if
                # holding off for one decision would cost this useful touch.
                check()
                delay = _Wait(actor)
                later = play(sim, size, NeuralTeam(delay), slot, seed, steps, launch, height=height)
                if not later["useful"] and delay.row is not None:
                    self.launches.append(delay.row)
                    counts["loft_prompt"] += 1
                    counts["loft_frames"] += 1
                return
            # The setup's run-up is artificial. Use the pilot for airborne
            # control only, never to prescribe throttle, steering or takeoff.
            path = encode_flight(steps, scores, start=launch + 1)
            if path is None:
                return
            self.paths[height, size].append(path)
            counts["loft_frames"] += len(path[0])
            if outcome["early"]:
                check()
                delay = _Wait(actor)
                later = play(sim, size, NeuralTeam(delay), slot, seed, steps, launch, height=height)
                if later["useful"] and delay.row is not None:
                    self.delays.append(delay.row)
                    counts["loft_delayed"] += 1
                    counts["loft_frames"] += 1
                    return
            if outcome["launched"] and not outcome["firstTouches"]:
                check()
                # Reproduce the student's own approach, button timing and
                # orientation before offering a correction after the double jump.
                retry = _Recovery(actor, steps, rng.randint(5, 10))
                recovered = play(sim, size, retry, slot, seed, steps, launch, height=height)
                if recovered["useful"] and retry.start is not None:
                    correction = encode_flight(retry.steps, scores, start=retry.start)
                    if correction is not None:
                        self.recoveries.append(correction)
                        counts["loft_recovered"] += 1
                        counts["loft_frames"] += len(correction[0])
            return

    def sample(self, n, rng):
        if n <= 0 or sum(map(len, self.paths.values())) < 12:
            return None
        # Round-robin through shuffled pools. Learn early pitch, sustained
        # climb and the final approach without repeating a decision.
        pools = [rng.sample(list(pool), len(pool)) for pool in self.paths.values() if pool]
        repairs = rng.sample(list(self.recoveries), len(self.recoveries))
        rows = []
        while pools and len(rows) < n:
            rng.shuffle(pools)
            for pool in pools:
                x, y = pool.pop()
                middle = (4 + len(x)) // 2
                for i in (rng.randrange(4), rng.randrange(4, middle), rng.randrange(middle, len(x))):
                    rows.append((x[i], y[i]))
                if repairs:
                    x, y = repairs.pop()
                    rows.extend((x[i], y[i]) for i in rng.sample(range(len(x)), 2))
                if len(rows) >= n:
                    break
            pools = [pool for pool in pools if pool]
        inputs = np.zeros((n, INPUTS), np.float32)
        targets = np.full((n, 8), -1, np.int64)
        slots = rng.sample(range(n), n)
        # Never flood the jump head with negative examples from high misses.
        pairs = min(len(self.delays), len(self.launches), n//24)
        for jump, bank in enumerate((self.delays, self.launches)):
            for state in rng.sample(list(bank), pairs):
                slot = slots.pop()
                inputs[slot], targets[slot, 5] = state, jump
        for slot, (x, y) in zip(slots, rows):
            inputs[slot], targets[slot, 2:5], targets[slot, 6] = x, y[2:5], y[6]
        return inputs, targets
