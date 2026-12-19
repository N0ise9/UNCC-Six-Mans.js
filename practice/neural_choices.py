"""Counterfactual practice. Test an approach from the floor against staying low."""
from collections import deque
from math import dist, hypot
from random import Random

import numpy as np

import neural_acceleration
import neural_races
from arena import Controls
from neural_aerial_teacher import plan
from neural_entries import paired_kind, pilot, reset
from neural_features import CHANNELS, EVENTS, History, PLAY, V3_WIDTH, V4_WIDTH, V5_WIDTH, commands, labels
from neural_play import ScriptedTeam, threat
from simulation import Simulation


def _trial(sim, slot, route, style, clock, *, decision=None, burn=True, baseline=None):
    """A possible lesson needs an active clean contact and a safe follow-through."""
    side, size = slot % 2, len(sim._cars)//2
    allies = ScriptedTeam("defensive")
    rivals = ScriptedTeam(style)
    path, history, last = [], History(), None
    contact = None
    jumped = climbed = False
    for tick in range(44 + (decision or 0)):
        frames = [sim.neural_frame(i, clock - tick / 15) for i in range(2 * size)]
        team = frames[side::2]
        frame = frames[slot]
        controls = [None] * len(frames)
        buildup = decision is not None and decision >= 24 and tick < decision
        if buildup:
            controls = [Controls(throttle=float(hypot(*f.me.vel) < 450)) for f in frames]
        else:
            controls[side::2] = allies(team, tick == 0)
            controls[1-side::2] = rivals(frames[1-side::2], tick == 0)
        if contact is None:
            if decision is None:
                target = pilot(route, frame, tick)
            elif tick < decision:
                target = controls[slot] if buildup else neural_races.drive(frame, False)
            else:
                if tick == decision:
                    race = neural_races.read(frame)
                    if not race:
                        return None
                    if route == "aerial":
                        flight = plan(frame)
                        if not flight or not race.safe(flight.eta):
                            return None
                target = (flight.action(frame, tick-decision) if route == "aerial"
                          else neural_races.drive(frame, burn))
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
        if baseline is not None:
            # Even an unproductive, simultaneous or intercepted earlier
            # contact rules out a demonstrated time advantage.
            if any(f.touched for f in sim._frames) or goal:
                return False
            if tick == baseline + 2:
                return True
            continue
        if car.demolished or after.scores[1-side] or threat(after, -car.direction) > .08:
            return None
        if decision is not None and sim._cars[slot].get_state().car_contact_cooldown_timer > 0:
            return None
        if contact is not None:
            if any(f.touched for i, f in enumerate(sim._frames) if i != slot):
                return None
            if goal or tick - contact >= 7:
                gain = (after.ball[1] - origin) * car.direction
                if not goal and gain < 155:
                    return None
                return (contact, gain, path[decision:])
            continue
        if any(f.touched for i, f in enumerate(sim._frames) if i != slot):
            return None
        jumped |= frame.me.grounded and last.jump and not car.grounded
        climbed |= car.grounded and abs(car.pos[0]) > 3750 and car.pos[2] > 225
        if after.touched:
            valid = ((route == "wall" and climbed and car.grounded and car.pos[2] > 225)
                     or (route == "aerial" and jumped and not car.grounded and car.pos[2] > 250)
                     or (route == "low" and not jumped and not climbed and car.grounded and car.pos[2] < 75))
            if (not valid or tick < (decision or 0) + 3 or dist(frame.velocity, after.velocity) < 220
                    or after.velocity[1] * car.direction < 300):
                return None
            contact, origin = tick, after.ball[1]
        if goal or tick > 34 + (decision or 0) and contact is None:
            return None
    return None


def _trajectory(steps):
    x = np.stack([np.concatenate((now, prior)) for now, prior, _ in steps])
    y = np.asarray([action for _, _, action in steps], dtype=np.int64)
    return x, y


def race_example(sim, size, slot, rng, high, *, short=False):
    """Re-run the same approach without jumping, or with throttle alone."""
    seed = rng.getrandbits(60)
    clock = rng.uniform(12., 300.)
    lead = rng.randint(24, 52) if rng.random() < (.35 if short else .62) else 0
    decision = lead or (0 if short else rng.randrange(6 if high else 10))

    def run(route, burn, baseline=None):
        sim.fresh_cars()
        neural_races.reset(sim, size, slot, Random(seed), high, lead, short=short)
        return _trial(sim, slot, route, "aggressive", clock, decision=decision, burn=burn,
                      baseline=baseline)

    faster = run("aerial" if high else "low", True)
    if not faster or not any(row[2][6] for row in faster[2]):
        return None
    if not run("low", high, baseline=faster[0]):
        return None
    return _trajectory(faster[2])


class Choices:
    """Bounded cue-free examples, independent of PPO and of qualification games."""
    def __init__(self):
        self.fields = {}
        self.paths = {}
        self.races = {}
        self.motion = {}
        self.starts = {}

    @staticmethod
    def report(counts):
        lessons = ("flight", "sprint", *neural_acceleration.KINDS)
        measures = ("decisions", "fuel", "boosting", "supersonic", "runUps", "accelerated",
                    "takeoffs", "jumped")
        return [dict(size=n, lessons={k: counts[f"race_{n}_{k}"] for k in lessons},
                     match={k: counts[f"race_{n}_{k}"] for k in measures}) for n in (1, 2, 3)]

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
        self.paths.setdefault((size, route), deque(maxlen=12)).append(_trajectory(result[2]))

    def practice(self, rng, stats):
        size = rng.randrange(1, 4)
        slot = rng.randrange(2*size)
        if size not in self.fields:
            self.fields[size] = Simulation(rng.getrandbits(60), size, reference=True)
        sim = self.fields[size]
        for high, name in ((False, "sprint"), (True, "flight")):
            route = race_example(sim, size, slot, rng, high, short=not high and rng.random() < .62)
            if route:
                self.races.setdefault(name, deque(maxlen=48)).append(route)
                stats[f"race_{size}_{name}"] += 1
        # Refill the small bank on restart. Once each skill has enough
        # independent examples, try just one new proposal per generation.
        missing = [k for k in neural_acceleration.KINDS if len(self.motion.get(k, ())) < 6]
        for kind in missing or (rng.choice(neural_acceleration.KINDS),):
            route = neural_acceleration.try_run(sim, size, slot, rng, kind)
            if route:
                self.motion.setdefault(kind, deque(maxlen=48)).append(route)
                stats[f"race_{size}_{kind}"] += 1

    def observe(self, rollout):
        """Rehearse rare button starts with the *actual* preceding play.

        Fresh resets are easy to distinguish from long matches. Select ordinary
        field decisions with known previous inputs, including support negatives.
        Never use a sampled action as its own label.
        """
        x, y = rollout.states, rollout.teacher
        live = ((x[:, 35] == 1) & (x[:, 36] == 0) & (x[:, 3] == 0) &
                (x[:, PLAY.start + 3*EVENTS] == 1) & (x[:, 34] > .05) &
                ~(x[:, V4_WIDTH:V5_WIDTH] != 0).any(axis=1))
        off = x[:, V3_WIDTH + 6] == -1
        for name, mask in (
                ("launch", (y[:, 5] == 1) & (y[:, 6] == 1) & (y[:, 7] < 0)),
                ("burn", off & (y[:, 6] == 1) & (y[:, 5] <= 0) & (y[:, 7] < 0)),
                ("hold", off & (y[:, 6] == 0) & (y[:, 5] == 0))):
            bank = self.starts.setdefault(name, deque(maxlen=256))
            for i in np.flatnonzero(live & mask):
                bank.append((x[i].copy(), y[i].copy()))

    def _mix_races(self, demos, rng):
        # Use only the previously unallocated rows. Pair long runs with
        # short ground races so a fast approach need not imply a jump.
        for offset, source in ((7, self.races), (10, self.motion)):
            banks = [b for b in source.values() if len(b) >= 6]
            if not banks:
                continue
            x, y = (a[offset::11] for a in demos)
            for i in range(0, len(x), 5):
                path, controls = rng.choice(rng.choice(banks))
                length = min(5, len(path), len(x)-i)
                jumps = np.flatnonzero((controls[:, 5] == 1) & (path[:, 35] == 1))
                if offset == 10 and rng.random() < .5:
                    jumps = np.flatnonzero(controls[:, 5] == 1)
                pulse = int(rng.choice(jumps)) if len(jumps) else 0
                start = rng.choice((0, min(len(path)-length, max(0, pulse-1)),
                                    rng.randint(0, len(path)-length)))
                x[i:i+length] = path[start:start+length]
                y[i:i+length] = controls[start:start+length]
        banks = [b for name, b in self.starts.items() if len(b) >= (12 if name == "launch" else 32)]
        if len(banks) >= 2 and len(self.starts["hold"]) >= 32:
            x, y = (a[7::33] for a in demos)
            for i in range(len(x)):
                x[i], y[i] = rng.choice(rng.choice(banks))

    def mix(self, demos, rng):
        """Include the lead-in, jump press/release and ascent along with contact."""
        self._mix_races(demos, rng)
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
