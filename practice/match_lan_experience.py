"""Local, anonymous Soccar starting positions. No actions or outcomes are stored."""
from dataclasses import asdict, dataclass
from itertools import combinations
import json
from math import dist, hypot, isfinite, pi
from random import Random

from policy import save_snapshot


FILE = "lan-experience.json"
LIMIT = 24
_MAX_BYTES = 192*1024
_BIG = (3, 4, 15, 18, 29, 30)  # Soccar pads sorted by field Y, then X


def _numbers(values, length):
    return (len(values) == length and all(type(n) in (int, float) and -10000 <= n <= 10000
                                          for n in values))


def _car(row):
    if not _numbers(row, 13):
        return False
    x, y, z = abs(row[0]), abs(row[1]), row[2]
    # Only restart on the flat floor. Wall contacts, active jumps and
    # demolitions cannot be reconstructed from another car's public pose.
    return (x <= 3800 and (y <= 4820 or x < 680 and y <= 5630) and x+y < 7540
            and 10 <= z <= 32 and abs(row[5]) <= 170 and hypot(*row[3:6]) <= 2350
            and abs(row[6]) + abs(row[8]) <= .3 and abs(row[7]) <= pi+.001
            and hypot(*row[9:12]) <= 6.1 and 0 <= row[12] <= 100)


def _turn(v):
    return -v[0], -v[1], v[2]


@dataclass(frozen=True, slots=True)
class Situation:
    """Pure numbers, safe to send to an independent simulation worker."""
    side: int
    cars: tuple
    ball: tuple
    velocity: tuple
    spin: tuple
    pads: tuple

    def valid(self):
        if (type(self.side) is not int or self.side not in (0, 1)
                or len(self.cars) not in (2, 4, 6) or not all(map(_car, self.cars))
                or not _numbers(self.ball, 3) or not _numbers(self.velocity, 3)
                or not _numbers(self.spin, 3) or not _numbers(self.pads, 34)
                or hypot(*self.velocity) > 6010 or hypot(*self.spin) > 6.1
                or any(not 0 <= t <= (10. if i in _BIG else 4.) for i, t in enumerate(self.pads))):
            return False
        x, y, z = abs(self.ball[0]), abs(self.ball[1]), self.ball[2]
        if (not 80 <= z <= 1960 or x > 3930 or y > 4910 or x+y > 7620
                or x+y < 5 and z < 100 and hypot(*self.velocity) < 10):
            return False
        points = [row[:3] for row in self.cars] + [self.ball]
        return all(dist(a, b) >= 180 for a, b in combinations(points, 2))

    def mirrored(self):
        """Rotate the entire field and swap Blue/Orange, preserving handedness."""
        def rotate(c):
            yaw = c[7]-pi if c[7] > 0 else c[7]+pi
            return (*_turn(c), *_turn(c[3:6]), c[6], yaw, c[8], *_turn(c[9:12]), c[12])

        cars = tuple(rotate(self.cars[i ^ 1]) for i in range(len(self.cars)))
        return Situation(1-self.side, cars, _turn(self.ball), _turn(self.velocity),
                         _turn(self.spin), self.pads[::-1])

    def restore(self, sim):
        from simulation import rs
        if len(sim._cars) != len(self.cars) or not self.valid():
            raise ValueError("Invalid Soccar practice position")
        sim._begin(False)
        sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(*self.ball), vel=rs.Vec(*self.velocity),
                                                ang_vel=rs.Vec(*self.spin)))
        for car, row in zip(sim._cars, self.cars, strict=True):
            rot = rs.Angle(pitch=row[6], yaw=row[7], roll=row[8]).as_rot_mat()
            car.set_state(rs.CarState(pos=rs.Vec(*row[:3]), vel=rs.Vec(*row[3:6]),
                                      rot_mat=rot, ang_vel=rs.Vec(*row[9:12]), boost=row[12],
                                      is_supersonic=hypot(*row[3:6]) >= rs.RLConst.SUPERSONIC_START_SPEED,
                                      is_on_ground=True, wheels_with_contact=(True,)*4))
        pads = sorted(sim._arena.get_boost_pads(), key=lambda p: (p.get_pos().y, p.get_pos().x))
        for pad, timer in zip(pads, self.pads, strict=True):
            pad.set_state(rs.BoostPadState(cooldown=timer, is_active=timer == 0))
        sim._observe()


def from_replay(frame):
    """Accept a single visible state. Unobserved spin and timers start neutral."""
    try:
        cars = (frame.me, *frame.others)
        if (frame.kickoff or frame.flip_available is False or len(cars) not in (2, 4, 6)
                or len({c.id for c in cars}) != len(cars)
                or any(c.demolished or not c.grounded or c.team not in (0, 1) for c in cars)):
            return None
        # The controlled car is first on its side. Incoming RLBot indices
        # and replay IDs are never used to identify cars in the new arena.
        teams = [[c for c in cars if c.team == side] for side in (0, 1)]
        rows = tuple((*c.pos, *c.vel, c.pitch, c.yaw, c.roll, *c.angular, c.boost)
                     for pair in zip(*teams, strict=True) for c in pair)
        timers = (0.,)*34
        if frame.pads:
            pads = sorted(frame.pads, key=lambda p: (round(p[1]), round(p[0])))
            if (len({(round(x), round(y)) for x, y, _, _ in pads}) != 34
                    or tuple(i for i, p in enumerate(pads) if p[2]) != _BIG):
                return None
            timers = tuple(p[3] for p in pads)
        state = Situation(frame.me.team, rows, tuple(frame.ball), tuple(frame.velocity),
                          (0., 0., 0.) if frame.spin is None else tuple(frame.spin), timers)
        return state if state.valid() else None
    except (AttributeError, TypeError, ValueError, OverflowError, IndexError):
        return None


def _read(home):
    try:
        with (home/"match"/FILE).open("rb") as fp:
            data = fp.read(_MAX_BYTES+1)
        if len(data) > _MAX_BYTES:
            return []
        doc = json.loads(data)
        if (doc.keys() != {"version", "positions"} or doc["version"] != 1
                or not isinstance(doc["positions"], list) or len(doc["positions"]) > LIMIT):
            return []
        result = []
        for row in doc["positions"]:
            if row.keys() != {"side", "cars", "ball", "velocity", "spin", "pads"}:
                return []
            state = Situation(row["side"], tuple(map(tuple, row["cars"])), tuple(row["ball"]),
                              tuple(row["velocity"]), tuple(row["spin"]), tuple(row["pads"]))
            if not state.valid():
                return []
            result.append(state)
        return result
    except (OSError, ValueError, TypeError, AttributeError, RecursionError, OverflowError):
        return []


def recent(home, size, seed):
    """Only the practice scheduler calls this. No training labels accompany a start."""
    candidates = [s for s in _read(home) if len(s.cars) == 2*size]
    if not candidates:
        return None
    rng = Random(seed)
    scene = rng.choice(candidates)
    return scene.mirrored() if rng.getrandbits(1) else scene


def _append(home, state):
    try:
        positions = _read(home)
        if state not in positions:
            positions.append(state)
            save_snapshot(home/"match"/FILE, dict(version=1, positions=[asdict(s) for s in positions[-LIMIT:]]))
    except OSError:
        pass  # Optional practice data must never interrupt the LAN match.


def _challenge(f):
    """Capture before the local driver's contest or defensive decision."""
    me = f.me
    gap = dist(me.pos, f.ball)
    if not 550 <= gap <= 3250 or f.touched:
        return False
    d = me.direction
    if (d*f.velocity[1] < -720 and -3620 < d*f.ball[1] < 850
            and d*me.pos[1] < d*f.ball[1] and abs(f.ball[0]) < 2650):
        return True
    closing = sum(v*(b-x) for v, b, x in zip(me.vel, f.ball, me.pos))
    return closing > 240*gap and any(
        c.team != me.team and 400 < dist(c.pos, f.ball) < min(2300, gap+1200) for c in f.others)


class Recorder:
    """One pending write at most across all local seats. Never wait for disk."""
    def __init__(self, home, writer):
        self.home, self.writer = home, writer
        self.pending = self.last = None

    def offer(self, frame):
        try:
            if (self.writer is None or frame.kickoff or len(frame.pads) != 34
                    or not isfinite(frame.time) or self.last is not None and -2. < frame.time-self.last < 5.
                    or self.pending is not None and not self.pending.done()
                    or not _challenge(frame)):
                return
            state = from_replay(frame)
            if state is not None:
                self.last = frame.time
                self.pending = self.writer.submit(_append, self.home, state)
        except (AttributeError, TypeError, ValueError, RuntimeError, OSError, OverflowError):
            pass
