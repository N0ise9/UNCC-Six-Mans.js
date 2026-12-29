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


def _fractional_brake(pedal, forward):
    return abs(forward) > 25 and pedal*forward < 0 and abs(pedal) < 1


def brake_ticks(pedal, forward, remainder=0., *, window=8):
    """Opposing throttle is a full brake in RocketSim. Pulse it at 120 Hz.

    Carry sub-tick requests across consecutive braking decisions. At or
    below 25 uu/s RocketSim already applies proportional thrust, even if
    the pedal still opposes the last little bit of forward motion.
    """
    if not _fractional_brake(pedal, forward):
        return window, 0.
    requested = window*abs(pedal) + remainder
    ticks = min(window, max(0, int(requested + .5)))
    return ticks, requested-ticks


def release_brake(car, inputs):
    state = car.get_state()
    nose, velocity = state.rot_mat.forward, state.vel
    forward = velocity.x*nose.x + velocity.y*nose.y + velocity.z*nose.z
    if state.is_on_ground and forward * inputs.throttle < 0:
        inputs.throttle = 0.
        car.set_controls(inputs)


def write_field(root):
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
    folder = Path(root) / "soccar"
    folder.mkdir()
    with (folder / "practice.cmf").open("wb") as mesh:
        mesh.write(pack("<2I", len(triangles), len(vertices)))
        for triangle in triangles:
            mesh.write(pack("<3I", *triangle))
        for x, y, z in vertices:
            mesh.write(pack("<3f", x / 50, y / 50, z / 50))
    return folder


@cache
def _init_field():
    with TemporaryDirectory() as root:
        write_field(root)
        rs.init(root)


def _observe(car: rs.Car, state: rs.CarState, slot_id=None) -> Car:
    angle = state.rot_mat.as_angle()
    return Car(car.id if slot_id is None else slot_id, car.team, state.pos.as_tuple(), state.vel.as_tuple(),
               angle.yaw, state.boost, state.is_on_ground, angle.pitch,
               angle.roll, state.is_demoed, state.ang_vel.as_tuple())


def _pickup_order(arena, cars):
    """Measure RocketSim's native tie order before any match clock starts."""
    # get_cars() reports ID order, but simultaneous pickups can be decided
    # in a different order for every arena. Play a round robin in N-1 ticks.
    # Each pair straddles its own pad, with clear space between the cars.
    pads = [p for p in arena.get_boost_pads() if not p.is_big][:len(cars) // 2]
    if len(pads) * 2 != len(cars):
        return None
    pairs = cars[:]
    wins = {c.id: 0 for c in cars}
    for _ in range(len(cars) - 1):
        for i, pad in enumerate(pads):
            pad.set_state(rs.BoostPadState())
            # At pad height the wheels stay off the floor during calibration.
            x, y, z = pad.get_pos().as_tuple()
            pairs[i].set_state(rs.CarState(pos=rs.Vec(x, y - 90, z), boost=5))
            pairs[-1 - i].set_state(rs.CarState(pos=rs.Vec(x, y + 90, z), boost=5))
        arena.step(1)
        for i in range(len(pads)):
            a, b = pairs[i], pairs[-1 - i]
            amounts = a.get_state().boost, b.get_state().boost
            if amounts not in ((17., 5.), (5., 17.)):
                return None
            wins[a.id if amounts[0] > amounts[1] else b.id] += 1
        # Hold one car fixed and rotate all the other opponents.
        pairs = [pairs[0], pairs[-1], *pairs[1:-1]]
    if sorted(wins.values()) != list(range(len(cars))):
        return None  # The engine did not produce a consistent total order.
    return sorted(cars, key=lambda c: -wins[c.id])


def _select_reference_cars(arena, priority):
    """Select real car bodies for the seeded slots, then check every tie again."""
    pool = []
    for count in (18, 32):
        pool.extend(arena.add_car(i % 2) for i in range(len(pool), count))
        order = _pickup_order(arena, pool)
        if order is None:
            return None
        selected = []
        for car in order:
            if car.team == priority[len(selected)] % 2:
                selected.append(car)
                if len(selected) == len(priority):
                    break
        if len(selected) < len(priority):
            continue
        for car in pool:
            if car not in selected:
                arena.remove_car(car)
        if _pickup_order(arena, selected[::-1]) == selected:
            return [car for _, car in sorted(zip(priority, selected))]
        return None
    return None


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
    For opt-in reference matches, stable_pickups reports whether native
    same-tick pickup priority was verified. Collision physics can still vary.
    """

    def __init__(self, seed: int, size: int = 1, *, reference=False, stable_pickups=False):
        if type(size) is not int or size not in (1, 2, 3):
            raise ValueError("Team size must be 1, 2 or 3")
        if stable_pickups and not reference:
            raise ValueError("Stable pickups require reference physics")
        _init_field()
        self._random = Random(seed)
        self._priority = None
        if stable_pickups:
            # Keep match starts on their original random stream. Both policies
            # and both color swaps share the same slot priority for this seed.
            self._priority = list(range(size * 2))
            Random(f"pickup-order-v1/{seed}").shuffle(self._priority)
        self._new_arena(size, reference)
        self._inputs = [rs.CarControls() for _ in self._cars]
        self._frames = None

    def _new_arena(self, size, reference):
        self._arena = rs.Arena(rs.GameMode.SOCCAR)
        self.stable_pickups = False
        if self._priority:
            try:
                self._cars = _select_reference_cars(self._arena, self._priority)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                self._cars = None
            self.stable_pickups = self._cars is not None
            if not self.stable_pickups:
                # Unknown binding behavior or no matching lineup. Discard all
                # probes and expose the fallback to the evaluation caller.
                self._arena = rs.Arena(rs.GameMode.SOCCAR)
        if not self.stable_pickups:
            self._cars = [self._arena.add_car(t) for t in (rs.Team.BLUE, rs.Team.ORANGE) * size]
        if reference:
            # Random respawn locations would give identical policies different
            # chances after a demolition. Bumps and ball collisions stay on.
            mutators = self._arena.get_mutator_config()
            mutators.demo_mode = rs.DemoMode.DISABLED
            self._arena.set_mutator_config(mutators)

    def fresh_cars(self):
        """Clear residual wheel impulses before an independent training reset."""
        self._frames = None
        if self._priority:
            self._new_arena(len(self._cars) // 2, True)
            return
        # Repositioning alone can leave suspension state after a short dodge.
        # Keep the pitch and its collision meshes. Only replace car bodies.
        teams = [car.team for car in self._cars]
        for car in self._cars:
            self._arena.remove_car(car)
        self._cars = [self._arena.add_car(team) for team in teams]

    def _begin(self, kickoff):
        self.brake_slots = ()
        self._brake_remainder = {}
        self.brake_requests = [0] * len(self._cars)
        self.brake_ticks = [0] * len(self._cars)
        self._pad_tick = None
        self._pad_layout = None
        self._arena.reset_kickoff(self._random.randrange(2**31))
        self._start = self._arena.tick_count
        self._scores = self._arena.blue_score, self._arena.orange_score
        self._last_contact = [-3] * len(self._cars)
        self.opening_hits = {} if kickoff else None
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

    def _observe(self, touches=None, *, contacts_only=False, with_flips=False, brake_states=None):
        arena = self._arena
        tick = arena.tick_count
        if touches is None:
            touches = [False] * len(self._cars)
        observed = []
        flips = [] if with_flips else None
        for i, car in enumerate(self._cars):
            state = car.get_state()
            if brake_states is not None:
                brake_states[i] = state
            if not contacts_only:
                # Native IDs of the selected bodies vary between arenas.
                observed.append(_observe(car, state, i + 1 if self.stable_pickups else None))
                if with_flips:
                    flips.append(state.has_flip_or_jump())
            # A single impact can register on consecutive physics ticks,
            # including either side of a decision boundary. Reward it once.
            hit = state.ball_hit_info
            if hit.is_valid:
                contact = hit.tick_count_when_hit
                if contact >= tick - 2 and contact > self._last_contact[i] + 2:
                    touches[i] = True
                    # Multiple physics ticks share a control decision. Retain
                    # first contact order even when a car touches again.
                    if self.opening_hits is not None:
                        self.opening_hits.setdefault(i, contact)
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
                              scores, touches[i], self._kickoff, flip_available=flips[i] if with_flips else None)
                        for i, car in enumerate(cars)]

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

    def _brake_releases(self, controls, window, states=None):
        """Accumulate fractional requests independently for each opted-in car."""
        releases = {}
        for slot in self.brake_slots:
            action = controls[slot]
            pedal = action.throttle
            if action.boost or action.jump or action.handbrake or not 0 < abs(pedal) < 1:
                self._brake_remainder.pop(slot, None)
                continue
            if states is None:
                car = self.frame(slot).me
                if not car.grounded or car.demolished:
                    self._brake_remainder.pop(slot, None)
                    continue
                velocity, angle = car.vel, car
            else:
                # Same angle conversion and arithmetic as the full frame,
                # including at the 25 uu/s brake-to-reverse boundary.
                state = states[slot]
                if not state.is_on_ground or state.is_demoed:
                    self._brake_remainder.pop(slot, None)
                    continue
                velocity, angle = state.vel.as_tuple(), state.rot_mat.as_angle()
            forward = ((velocity[0]*cos(angle.yaw) + velocity[1]*sin(angle.yaw))*cos(angle.pitch)
                       + velocity[2]*sin(angle.pitch))
            if not _fractional_brake(pedal, forward):
                self._brake_remainder.pop(slot, None)
                continue
            ticks, carry = brake_ticks(pedal, forward, self._brake_remainder.get(slot, 0.),
                                       window=window)
            self._brake_remainder[slot] = carry
            if window == 1:
                self.brake_requests[slot] += 1
                self.brake_ticks[slot] += ticks
                # Select either a full brake or coast. A tiny pedal value
                # alone could fall inside the engine's throttle dead zone.
                inputs = self._inputs[slot]
                inputs.throttle = (1. if pedal > 0 else -1.) if ticks else 0.
                self._cars[slot].set_controls(inputs)
            elif ticks < window:
                releases.setdefault(ticks, []).append(slot)
        return releases

    def step_neural(self, *controls: Controls, recovery=None, reset_contact=None, refine=None,
                    midpoint_only=False) -> bool:
        """Advance one 15 Hz window, stopping at the first goal.

        By default hold the inputs for four 60 Hz steps. With feedback,
        tick zero uses the supplied commands. Before ticks 1 through 7,
        refine(tick, frames) returns all cars' commands from fresh physics.
        In midpoint-only evaluation, call refine only before tick 4. Keep
        all eight contact, goal and fractional-brake checks. Callers needing
        exact ball-down timing must use full feedback instead.
        Touches accumulate for the whole window in either case.
        """
        if midpoint_only and (refine is None or recovery is not None or reset_contact is not None):
            raise ValueError("Midpoint feedback requires an isolated control callback")
        self._apply(controls)
        arena = self._arena
        touches = [False] * len(self._cars)
        self.brake_requests = [0] * len(self._cars)
        self.brake_ticks = [0] * len(self._cars)
        stride = 2 if refine is None else 1
        brake_states = [None] * len(self._cars) if midpoint_only else None
        releases = self._brake_releases(controls, 8) if refine is None else {}
        if reset_contact is not None:
            prior = self._cars[0].get_state()
            ball_pos = arena.ball.get_state().pos.as_tuple()
        for start in range(0, 8, stride):
            if refine is not None:
                if start:
                    if not midpoint_only or start == 4:
                        controls = refine(start, self._frames)
                    # Restore the requested pedal after any single-tick pulse.
                    self._apply(controls)
                # A new pedal request can arrive on any tick. Use the
                # latest direction of travel even after crossing zero.
                states = brake_states if start not in (0, 4) else None
                releases = self._brake_releases(controls, 1, states)
            if recovery is None and reset_contact is None and not releases:
                arena.step(stride)
            else:
                for tick in range(start, start + stride):
                    for slot in releases.get(tick, ()):
                        # If we already stopped, the pedal now requests
                        # proportional reverse or forward acceleration.
                        release_brake(self._cars[slot], self._inputs[slot])
                    arena.step(1)
                    if reset_contact is not None:
                        learner = self._cars[0]
                        state = learner.get_state()
                        if not prior.has_flip_or_jump() and state.has_flip_or_jump():
                            # The contact impulse can rotate the car several
                            # degrees before the next controller observation.
                            reset_contact(_observe(learner, prior), ball_pos)
                        prior = state
                        ball_pos = arena.ball.get_state().pos.as_tuple()
                    if recovery is not None:
                        learner = self._cars[0]
                        state = learner.get_state()
                        recovery.recovery_tick(_observe(learner, state), controls[0], any(state.wheels_with_contact))
            if start + stride == 8 or arena.blue_score != self._scores[0] or arena.orange_score != self._scores[1]:
                break
            if midpoint_only and start != 3:
                self._observe(touches, contacts_only=True, brake_states=brake_states)
            else:
                self._observe(touches, contacts_only=refine is None, with_flips=refine is not None)
        self._observe(touches)
        return any(self._frames[0].scores)
