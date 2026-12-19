"""Counterfactual practice. Test an approach from the floor against staying low."""
from collections import deque
from math import dist
from random import Random

import numpy as np

from neural_entries import paired_kind, pilot, reset
from neural_features import CHANNELS, History, commands, labels
from neural_play import ScriptedTeam, threat
from simulation import Simulation


def _trial(sim, slot, route, style, clock):
    """A possible lesson needs an active clean contact and a safe follow-through."""
    side, size = slot % 2, len(sim._cars)//2
    allies = ScriptedTeam("defensive")
    rivals = ScriptedTeam(style)
    path, history, last = [], History(), None
    contact = None
    jumped = climbed = False
    for tick in range(44):
        frames = [sim.neural_frame(i, clock - tick / 15) for i in range(2 * size)]
        team = frames[side::2]
        frame = frames[slot]
        controls = [None] * len(frames)
        controls[side::2] = allies(team, tick == 0)
        controls[1-side::2] = rivals(frames[1-side::2], tick == 0)
        if contact is None:
            target = pilot(route, frame, tick)
            action = labels({name: getattr(target, name) for name in CHANNELS})
            if -1 in action:
                return None
            x = history.observe(frame, last)
            prev = path[-2][0] if len(path) > 1 else path[0][0] if path else x
            path.append((x, prev, action))
            controls[slot] = last = commands(action)
        goal = sim.step_neural(*controls)
        after = sim.frame(slot)
        car = after.me
        if car.demolished or after.scores[1-side] or threat(after, -car.direction) > .08:
            return None
        if contact is not None:
            if any(f.touched for i, f in enumerate(sim._frames) if i != slot):
                return None
            if goal or tick - contact >= 7:
                gain = (after.ball[1] - origin) * car.direction
                if not goal and gain < 155:
                    return None
                return (contact, gain, path)
            continue
        if any(f.touched for i, f in enumerate(sim._frames) if i != slot):
            return None
        jumped |= frame.me.grounded and last.jump and not car.grounded
        climbed |= car.grounded and abs(car.pos[0]) > 3750 and car.pos[2] > 225
        if after.touched:
            valid = ((route == "wall" and climbed and car.grounded and car.pos[2] > 225)
                     or (route == "aerial" and jumped and not car.grounded and car.pos[2] > 250)
                     or (route == "low" and not jumped and not climbed and car.grounded and car.pos[2] < 75))
            if (not valid or tick < 3 or dist(frame.velocity, after.velocity) < 220
                    or after.velocity[1] * car.direction < 300):
                return None
            contact, origin = tick, after.ball[1]
        if goal or tick > 34 and contact is None:
            return None
    return None


class Choices:
    """Bounded cue-free examples, independent of PPO and of qualification games."""
    def __init__(self):
        self.fields = {}
        self.paths = {}

    def compare(self, rng, stats):
        size = rng.randrange(1, 4)
        slot = rng.randrange(size * 2)
        seed, level = rng.getrandbits(60), rng.random()
        style = rng.choice(("defensive", "aggressive", "control"))
        clock = rng.uniform(10., 300.)
        if size not in self.fields:
            self.fields[size] = Simulation(seed, size, reference=True)
        sim = self.fields[size]
        # Repeat with only the ball's velocity changed. Neither a car's
        # position nor its starting speed can identify the winning action.
        option = paired_kind(Random(seed))
        for kind in (option, "low"):
            self._compare(sim, size, slot, seed, level, kind, option, style, clock, stats)

    def _compare(self, sim, size, slot, seed, level, kind, option, style, clock, stats):
        def simulate(route):
            # Recreate the entire start, including every other car and
            # suspension state. Opponents react to each route independently.
            sim.fresh_cars()
            reset(sim, size, slot, Random(seed), level, kind=kind)
            return _trial(sim, slot, route, style, clock)

        high, low = simulate(option), simulate("low")
        key = f"transfer_{size}_"
        stats[key + "compared"] += 1
        # Favour cheap ground play in a close call. A high-risk approach
        # must get there earlier and produce at least comparable progress.
        if high and (not low or high[0] + 3 < low[0] and high[1] >= low[1]):
            route, result = option, high
        elif low and (not high or low[0] <= high[0] and low[1] >= high[1]):
            route, result = "low", low
        else:
            return
        stats[key + ("declined" if route == "low" else "selected")] += 1
        stats[f"entry_{size}_{route}"] += 1
        steps = result[2]
        x = np.stack([np.concatenate((now, prior)) for now, prior, _ in steps])
        y = np.asarray([action for _, _, action in steps], dtype=np.int64)
        self.paths.setdefault((size, route), deque(maxlen=12)).append((x, y))

    def mix(self, demos, rng):
        """Include the lead-in, jump press/release and ascent along with contact."""
        choices = [bank for bank in self.paths.values() if len(bank) >= 3]
        if {route for (_, route), bank in self.paths.items() if len(bank) >= 3} != {"aerial", "wall", "low"}:
            return
        for offset in (2, 5):
            x, y = (array[offset::11] for array in demos)
            i = 0
            while i < len(x):
                path, controls = rng.choice(rng.choice(choices))
                length = min(len(x)-i, 6, len(path))
                start = rng.choice((0, len(path)-length, rng.randint(0, len(path)-length)))
                x[i:i+length] = path[start:start+length]
                y[i:i+length] = controls[start:start+length]
                i += length
