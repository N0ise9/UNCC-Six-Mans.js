"""Soccar drills using RocketSim and a procedural practice field."""
from dataclasses import replace
from functools import cache
from math import atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path
from random import Random
from struct import pack
from tempfile import TemporaryDirectory

import RocketSim as rs

from arena import Car, Controls, Frame
from scenes import valid_scene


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


def _observe(car: rs.Car, state: rs.CarState) -> Car:
    angle = state.rot_mat.as_angle()
    return Car(car.id, car.team, state.pos.as_tuple(), state.vel.as_tuple(),
               angle.yaw, state.boost, state.is_on_ground, angle.pitch,
               angle.roll, state.is_demoed, state.ang_vel.as_tuple())


def _rotation(q):
    # review.rs emits (x,y,z,w). Give RocketSim the three world-space
    # axes directly so even a vertical aerial keeps its full attitude.
    x, y, z, w = q
    scale = 2 / sum(v * v for v in q)
    return rs.RotMat(
        rs.Vec(1 - scale * (y*y + z*z), scale * (x*y + w*z), scale * (x*z - w*y)),
        rs.Vec(scale * (x*y - w*z), 1 - scale * (x*x + z*z), scale * (y*z + w*x)),
        rs.Vec(scale * (x*z + w*y), scale * (y*z - w*x), 1 - scale * (x*x + y*y)))


def _replay_car(row):
    rotation = _rotation(row["q"])
    x, y, z = row["p"]
    up = rotation.up
    # The first observation lacks wheel contacts. Estimate support from
    # the nearby surface and car orientation. Physics takes over next tick.
    side, back, roof = (893, 6000, 643) if abs(y) > 5120 else (4096, 5120, 2048)
    grounded = ((z <= 32 and up.z > .7)
                or (z >= roof - 32 and up.z < -.7)
                or (abs(x) >= side - 32 and x * up.x < -.7 * side)
                or (abs(y) >= back - 32 and y * up.y < -.7 * back
                    and (back == 6000 or abs(x) >= 893 or z >= 643)))
    if abs(sum(a * b for a, b in zip(row["v"], up.as_tuple()))) > 200:
        grounded = False
    # A single replay sample cannot prove a spare jump or flip. Wait for
    # wheel contact before granting either to a car that starts in the air.
    return rs.CarState(pos=rs.Vec(*row["p"]), vel=rs.Vec(*row["v"]),
                       rot_mat=rotation, ang_vel=rs.Vec(*row["omega"]), boost=row["boost"],
                       is_supersonic=hypot(*row["v"]) >= rs.RLConst.SUPERSONIC_START_SPEED,
                       is_on_ground=grounded, wheels_with_contact=(grounded,) * 4,
                       has_jumped=not grounded, has_double_jumped=not grounded)


class Simulation:
    """Observe every car at 60 Hz while physics runs at 120 Hz.

    Slots alternate Blue, Orange for each pair of players. Both observations
    and controls use this same order, independent of RocketSim's car IDs.
    """

    def __init__(self, seed: int, size: int = 1, *, reference=False):
        if type(size) is not int or size not in (1, 2, 3):
            raise ValueError("Team size must be 1, 2 or 3")
        _init_field()
        self._random = Random(seed)
        self._arena = rs.Arena(rs.GameMode.SOCCAR)
        self._cars = [self._arena.add_car(t) for t in (rs.Team.BLUE, rs.Team.ORANGE) * size]
        self._inputs = [rs.CarControls() for _ in self._cars]
        if reference:
            # Random respawn locations would give identical policies different
            # chances after a demolition. Bumps and ball collisions stay on.
            mutators = self._arena.get_mutator_config()
            mutators.demo_mode = rs.DemoMode.DISABLED
            self._arena.set_mutator_config(mutators)
        self._frames = None

    def fresh_cars(self):
        """Clear residual wheel impulses before an independent training reset."""
        # Repositioning alone can leave suspension state after a short dodge.
        # Keep the pitch and its collision meshes. Only replace car bodies.
        teams = [car.team for car in self._cars]
        for car in self._cars:
            self._arena.remove_car(car)
        self._cars = [self._arena.add_car(team) for team in teams]
        self._frames = None

    def _begin(self, kickoff):
        self._pad_tick = None
        self._pad_layout = None
        self._arena.reset_kickoff(self._random.randrange(2**31))
        self._start = self._arena.tick_count
        self._scores = self._arena.blue_score, self._arena.orange_score
        self._last_contact = [-3] * len(self._cars)
        self._kickoff = kickoff

    def reset_scene(self, frame):
        """Start a fresh play from an anonymous replay observation."""
        if not valid_scene(frame, len(self._cars) // 2):
            raise ValueError("Invalid replay scene for this team size")
        self._begin(False)
        self._arena.ball.set_state(rs.BallState(pos=rs.Vec(*frame["ball"]),
                                                vel=rs.Vec(*frame["ballVelocity"]),
                                                ang_vel=rs.Vec(*frame["ballSpin"])))
        for car, row in zip(self._cars, frame["cars"]):
            car.set_state(_replay_car(row))
        self._observe()

    def reset(self, drill: str):
        if drill not in ("kickoff", "attack", "defend", "midfield"):
            raise ValueError(f"Unknown drill {drill!r}")
        self._begin(drill == "kickoff")
        if not self._kickoff:
            self._set_drill(drill)
        elif len(self._cars) > 2:
            # RocketSim seeds the set of spawns, but can assign them to
            # different car IDs across arenas. Give the same slots the
            # same mirrored starts in both versions of an evaluation.
            order = list(range(len(self._cars) // 2))
            self._random.shuffle(order)
            for team in (0, 1):
                cars = self._cars[team::2]
                spawns = sorted((c.get_state() for c in cars), key=lambda s: s.pos.x, reverse=bool(team))
                for car, index in zip(cars, order):
                    car.set_state(spawns[index])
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
        wing = 1 if x >= 0 else -1
        for slot, car in enumerate(self._cars):
            direction = 1 if car.team == rs.Team.BLUE else -1
            defending = direction == -side
            target_x, target_y = x, y
            if slot >= 4 and defending:
                # Rotate toward the far post while one teammate pressures
                # the ball and the other protects the net.
                cx, cy = -wing * uniform(1700, 2650), side * uniform(2700, 3650)
                target_x, target_y = -wing * 650, side * 4650
            elif slot >= 4:
                # Leave a deeper player in the center to cover a turnover.
                gap = uniform(3600, 4600) if side else uniform(3200, 3650)
                cx, cy = uniform(-1000, 1000), y - direction * gap
            elif slot >= 2 and defending:
                # Close from the ball side, clear of the keeper's lane.
                cx, cy = x + wing * uniform(600, 1400), y + side * uniform(350, 950)
            elif slot >= 2:
                # Support the play from the opposite wing.
                cx, cy = -wing * uniform(1900, 2800), y - direction * uniform(1500, 2600)
            elif defending:
                cx, cy = uniform(-1000, 1000), side * uniform(3850, 4650)
            else:
                cx = x + uniform(-1300, 1300)
                cy = y - direction * uniform(750, 2100)
            yaw = atan2(target_y - cy, target_x - cx) + uniform(-0.6, 0.6)
            speed = uniform(300, 1250)
            car.set_state(rs.CarState(pos=rs.Vec(cx, cy, 17),
                                      vel=rs.Vec(speed * cos(yaw), speed * sin(yaw), 0),
                                      rot_mat=rs.Angle(yaw=yaw).as_rot_mat(),
                                      boost=uniform(10, 90)))

    def _observe(self, touches=None, *, contacts_only=False):
        arena = self._arena
        tick = arena.tick_count
        if touches is None:
            touches = [False] * len(self._cars)
        observed = []
        for i, car in enumerate(self._cars):
            state = car.get_state()
            if not contacts_only:
                observed.append(_observe(car, state))
            # A single impact can register on consecutive physics ticks,
            # including either side of a decision boundary. Reward it once.
            hit = state.ball_hit_info
            if hit.is_valid:
                contact = hit.tick_count_when_hit
                if contact >= tick - 2 and contact > self._last_contact[i] + 2:
                    touches[i] = True
                    self._kickoff = False
                self._last_contact[i] = contact
        if contacts_only:
            return
        # A replay or skill reset can replace the state without advancing time.
        self._pad_tick = None
        ball = arena.ball.get_state()
        scores = arena.blue_score - self._scores[0], arena.orange_score - self._scores[1]
        elapsed = (tick - self._start) / 120
        cars = tuple(observed)
        pos, vel = ball.pos.as_tuple(), ball.vel.as_tuple()
        self._frames = [Frame(elapsed, car, cars[:i] + cars[i + 1:], pos, vel,
                              scores, touches[i], self._kickoff) for i, car in enumerate(cars)]

    def frame(self, slot: int) -> Frame:
        if self._frames is None:
            raise RuntimeError("Reset the drill before requesting a frame")
        return self._frames[slot]

    def neural_frame(self, slot: int, remaining=300.) -> Frame:
        """Share pad geometry for this play and dynamic measurements for one tick."""
        frame = self.frame(slot)
        tick = self._arena.tick_count
        if self._pad_tick != tick:
            if self._pad_layout is None:
                self._pad_layout = tuple((p, *p.get_pos().as_tuple()[:2], p.is_big)
                                         for p in self._arena.get_boost_pads())
            self._pads = tuple((x, y, big, p.get_state().cooldown) for p, x, y, big in self._pad_layout)
            self._spin = self._arena.ball.get_state().ang_vel.as_tuple()
            self._pad_tick = tick
        return replace(frame, spin=self._spin,
                       flip_available=self._cars[slot].get_state().has_flip_or_jump(),
                       pads=self._pads, remaining=remaining)

    def _apply(self, controls):
        if any(self.frame(0).scores):
            raise RuntimeError("Reset the drill after a goal")
        if len(controls) != len(self._cars):
            raise ValueError("Supply one action per car in slot order")
        # Reuse only the native input buffers. Every car gets all eight
        # channels on every step, including released buttons after a reset.
        for car, action, inputs in zip(self._cars, controls, self._inputs):
            inputs.throttle, inputs.steer = action.throttle, action.steer
            inputs.pitch, inputs.yaw, inputs.roll = action.pitch, action.yaw, action.roll
            inputs.jump, inputs.boost, inputs.handbrake = action.jump, action.boost, action.handbrake
            car.set_controls(inputs)

    def step(self, blue: Controls, orange: Controls, *extra: Controls) -> bool:
        """Apply all actions together. Stop the drill after a goal."""
        self._apply((blue, orange, *extra))
        self._arena.step(2)
        self._observe()
        return any(self._frames[0].scores)

    def step_neural(self, *controls: Controls) -> bool:
        """Hold one decision for four 60 Hz steps, or through the first goal."""
        self._apply(controls)
        arena = self._arena
        touches = [False] * len(self._cars)
        for step in range(4):
            arena.step(2)
            if step == 3 or arena.blue_score != self._scores[0] or arena.orange_score != self._scores[1]:
                break
            # Keep the same contact boundaries as step(). An early hit can
            # otherwise disappear or be masked by a later one before tick 8.
            self._observe(touches, contacts_only=True)
        self._observe(touches)
        return any(self._frames[0].scores)
