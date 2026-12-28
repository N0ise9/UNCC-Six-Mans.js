"""Short live attempts from earlier positions in full-speed practice games."""
from collections import deque
from dataclasses import dataclass
from math import dist

from match_policy import goal_lane
from neural_intercept import HORIZON, intercepts


@dataclass(frozen=True, slots=True)
class Situation:
    side: int
    cars: tuple
    ball: object
    pads: tuple
    defense_eta: float = HORIZON

    def restore(self, sim):
        # Only in-memory RocketSim states from the same training run. A fresh
        # arena has its own tick counter. Clear all historical touch records.
        from simulation import rs
        sim._begin(False)
        sim._arena.ball.set_state(self.ball)
        for car, (ident, state) in zip(sim._cars, self.cars, strict=True):
            if car.id != ident:
                raise ValueError("Inconsistent practice car ordering")
            state.ball_hit_info = rs.BallHitInfo()
            car.set_state(state)
        for pad, state in zip(sim._arena.get_boost_pads(), self.pads, strict=True):
            pad.set_state(state)
        sim._observe()


class Capture:
    """Bounded history of anonymous physics states. Never saved to disk."""
    def __init__(self, side):
        self.side = side
        self.history = deque(maxlen=24)
        self.pending = deque(maxlen=10)
        self.last = -100

    def observe(self, sim, frames, tick):
        first = frames[self.side]
        if first.kickoff or any(f.me.demolished for f in frames):
            self.history.clear()
            return
        if tick % 3 or goal_lane(first, self.side):
            return
        # Preserve velocity, rotation, fuel, flip state, spin and pad cooldowns.
        defense_eta = min((hit.time for hit in intercepts(first).values()
                           if hit.car.team != self.side), default=HORIZON)
        scene = Situation(self.side, tuple((c.id, c.get_state()) for c in sim._cars),
                          sim._arena.ball.get_state(),
                          tuple(p.get_state() for p in sim._arena.get_boost_pads()), defense_eta)
        self.history.append((tick, scene))

    def select(self, slot, release):
        # One attempt per distinct play. Start 0.8–1.2 seconds earlier so
        # the learner must make an approach and can still change the outcome.
        if release-self.last < 24:
            return
        for tick, scene in self.history:
            if not 12 <= release-tick <= 18:
                continue
            car = scene.cars[self.side+slot*2][1]
            gap = dist(car.pos.as_tuple(), scene.ball.pos.as_tuple())
            if 600 < gap < 3200 and car.is_on_ground:
                self.pending.append(scene)
                self.last = release
                return


def attempts(home, players, mode, generation, bank, limit):
    """Use the same worker pool. No instructor actions or labels enter play."""
    jobs = []
    while bank and len(jobs) < limit:
        scene = bank.popleft()
        index = len(jobs)
        opponent = (players[-2], "rush", players[-1])[(generation+index) % 3]
        jobs.append((home, players[-1], opponent, mode, scene.side, scene,
                     (1 << 106)+generation*1024+index, 4, True))
    return jobs


def select_duel(scenes, rng):
    # Prefer races the defender can affect during the 0.8–1.2s run-up.
    # If every approach is late, keep a chance to practice a recovery.
    close = [scene for scene in scenes if .4 <= scene.defense_eta <= 1.55]
    return rng.choice(close or scenes)


def pressure_pair(home, weights, mode, generation, bank):
    """Replay one successful opponent setup from *both* seats against full-speed play."""
    if not bank:
        return []
    scene = bank.popleft()
    # Keep the field and the players' velocities fixed. Norm has a fresh
    # policy sample on each side, and the other team decides from scratch.
    return [(home, weights, "Nexto", mode, side, scene,
             (1 << 107)+generation*1024+index, 4, True)
            for index, side in enumerate((scene.side, 1-scene.side))]


def pressure_stats():
    return dict(pairs=0, attackTouches=0, attackShots=0, attackGoals=0,
                defenseTouches=0, defenseSaves=0, conceded=0)


def record_pair(stats, results):
    if not results:
        return
    attack, defense = (game["counts"] for game in results)
    stats["pairs"] += 1
    for key, counts, name in (("attackTouches", attack, "openTouches"),
                              ("attackShots", attack, "shots"),
                              ("attackGoals", attack, "goalsFor"),
                              ("defenseTouches", defense, "openTouches"),
                              ("defenseSaves", defense, "saves"),
                              ("conceded", defense, "goalsAgainst")):
        stats[key] += int(bool(counts.get(name)))


def record(stats, results):
    """Count each observed outcome at most once per short attempt."""
    for game in results:
        counts = game["counts"]
        stats["attempts"] += 1
        stats["touches"] += int(bool(counts.get("openTouches")))
        for key in ("pressureWins", "shots", "retained", "saves"):
            stats[key] += int(bool(counts.get(key)))


def empty():
    return dict(attempts=0, touches=0, pressureWins=0, shots=0, retained=0, saves=0)
