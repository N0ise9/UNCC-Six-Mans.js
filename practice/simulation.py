"""Two-car drills using RocketSim and a procedural practice field."""
from functools import cache
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path
from random import Random
from struct import pack
from tempfile import TemporaryDirectory

import RocketSim as rs

from arena import Car, Controls, Frame


@cache
def _init_field():
    """RocketSim supplies the floor, side planes and ceiling.

    Build original faceted ramps, corners and goal boxes at the dimensions in
    https://wiki.rlbot.org/v5/botmaking/useful-game-values/. They approximate
    curved surfaces. No Rocket League asset files are used.
    """
    vertices, triangles = {}, []

    def face(a, b, c, d):
        i, j, k, l = (vertices.setdefault(v, len(vertices)) for v in (a, b, c, d))
        triangles.extend(((i, j, k), (i, k, l)))

    post, bar = 892.755, 642.775
    ramp = [(256 * (1 - sin(i * pi / 16)), 256 * (1 - cos(i * pi / 16))) for i in range(9)]
    profile = ramp + [(inset, 2048 - z) for inset, z in reversed(ramp)]
    for end in (1, -1):
        def point(x, y, z):
            return end * x, end * y, z

        # Sweep one open run of the perimeter from post to opposite post.
        # Rotate it 180 degrees at the other end.
        previous = None
        for inset, z in profile:
            bevel = (sqrt(2) - 1) * inset
            half = [(post, 5120), (1500, 5120 - inset),
                    (2944 - bevel, 5120 - inset), (4096 - inset, 3968 - bevel)]
            ring = [point(x, y, z) for x, y in half + [(x, -y) for x, y in reversed(half)]]
            if previous:
                for i in range(len(ring) - 1):
                    if i != 3 or previous[i][0] != ring[i][0]:  # skip native side plane
                        face(previous[i], previous[i + 1], ring[i + 1], ring[i])
            previous = ring

        def wall(x1, y1, x2, y2, bottom, top):
            face(point(x1, y1, bottom), point(x2, y2, bottom),
                 point(x2, y2, top), point(x1, y1, top))

        wall(-post, 5120, post, 5120, bar, 2048)
        wall(-post, 5120, -post, 6000, 0, bar)
        wall(-post, 6000, post, 6000, 0, bar)
        wall(post, 6000, post, 5120, 0, bar)
        face(point(-post, 6000, bar), point(post, 6000, bar),
             point(post, 5120, bar), point(-post, 5120, bar))

    # CMF stores triangle indices followed by coordinates in Bullet units.
    with TemporaryDirectory() as root:
        folder = Path(root) / "soccar"
        folder.mkdir()
        with (folder / "practice.cmf").open("wb") as mesh:
            mesh.write(pack("<2I", len(triangles), len(vertices)))
            for triangle in triangles:
                mesh.write(pack("<3I", *triangle))
            for x, y, z in vertices:
                mesh.write(pack("<3f", x / 50, y / 50, z / 50))
        rs.init(root)


def _controls(c: Controls) -> rs.CarControls:
    return rs.CarControls(throttle=c.throttle, steer=c.steer, pitch=c.pitch,
                          yaw=c.yaw, roll=c.roll, jump=c.jump, boost=c.boost,
                          handbrake=c.handbrake)


def _observe(car: rs.Car, state: rs.CarState) -> Car:
    angle = state.rot_mat.as_angle()
    return Car(car.id, car.team, state.pos.as_tuple(), state.vel.as_tuple(),
               angle.yaw, state.boost, state.is_on_ground, angle.pitch,
               angle.roll, state.is_demoed, state.ang_vel.as_tuple())


class Simulation:
    """Observe both perspectives at 60 Hz while physics runs at 120 Hz."""

    def __init__(self, seed: int):
        _init_field()
        self._random = Random(seed)
        self._arena = rs.Arena(rs.GameMode.SOCCAR)
        self._cars = [self._arena.add_car(t) for t in (rs.Team.BLUE, rs.Team.ORANGE)]
        self._frames = None

    def reset(self, drill: str):
        if drill not in ("kickoff", "attack", "defend", "midfield"):
            raise ValueError(f"Unknown drill {drill!r}")
        self._arena.reset_kickoff(self._random.randrange(2**31))
        self._start = self._arena.tick_count
        self._scores = self._arena.blue_score, self._arena.orange_score
        self._last_contact = [-3, -3]
        self._kickoff = drill == "kickoff"
        if not self._kickoff:
            self._set_drill(drill)
        self._observe()

    def _set_drill(self, drill: str):
        uniform = self._random.uniform
        side = {"attack": 1, "defend": -1, "midfield": 0}[drill]
        x = uniform(-1750, 1750)
        y = side * uniform(1500, 2700) if side else uniform(-850, 850)
        velocity = rs.Vec(uniform(-550, 550), side * uniform(400, 1400) if side
                          else uniform(-900, 900), uniform(0, 420))
        self._arena.ball.set_state(rs.BallState(pos=rs.Vec(x, y, rs.RLConst.BALL_REST_Z),
                                                vel=velocity))
        for car in self._cars:
            direction = 1 if car.team == rs.Team.BLUE else -1
            if direction == -side:
                cx, cy = uniform(-1000, 1000), side * uniform(3850, 4650)
            else:
                cx = x + uniform(-1300, 1300)
                cy = y - direction * uniform(750, 2100)
            yaw = atan2(y - cy, x - cx) + uniform(-0.6, 0.6)
            speed = uniform(300, 1250)
            car.set_state(rs.CarState(pos=rs.Vec(cx, cy, 17),
                                      vel=rs.Vec(speed * cos(yaw), speed * sin(yaw), 0),
                                      rot_mat=rs.Angle(yaw=yaw).as_rot_mat(),
                                      boost=uniform(10, 90)))

    def _observe(self):
        arena = self._arena
        ball = arena.ball.get_state()
        states = [car.get_state() for car in self._cars]
        cars = [_observe(car, state) for car, state in zip(self._cars, states)]
        scores = arena.blue_score - self._scores[0], arena.orange_score - self._scores[1]
        ticks = arena.tick_count - self._start
        # A single impact can register on consecutive physics ticks, including
        # either side of a decision boundary. Reward just the start of contact.
        touches = [False, False]
        for i, state in enumerate(states):
            hit = state.ball_hit_info
            if hit.is_valid:
                tick = hit.tick_count_when_hit
                touches[i] = tick >= arena.tick_count - 2 and tick > self._last_contact[i] + 2
                self._last_contact[i] = tick
        if any(touches):
            self._kickoff = False
        pos, vel = ball.pos.as_tuple(), ball.vel.as_tuple()
        self._frames = tuple(Frame(ticks / 120, cars[i], (cars[1 - i],), pos, vel,
                                   scores, touches[i], self._kickoff) for i in (0, 1))

    def frame(self, team: int) -> Frame:
        if self._frames is None:
            raise RuntimeError("Reset the drill before requesting a frame")
        return self._frames[team]

    def step(self, blue: Controls, orange: Controls) -> bool:
        """Apply both actions together. Stop the drill after a goal."""
        if any(self.frame(0).scores):
            raise RuntimeError("Reset the drill after a goal")
        self._cars[0].set_controls(_controls(blue))
        self._cars[1].set_controls(_controls(orange))
        self._arena.step(2)
        self._observe()
        return any(self._frames[0].scores)
