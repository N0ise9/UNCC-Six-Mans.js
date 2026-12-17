"""Check a proposed first ground action against its baseline in RocketSim."""
from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import numpy as np
import RocketSim as rs

from arena import Controls
from neural_features import INPUTS
from simulation import Simulation


_IDLE = Controls()


def _open_field(x, y):
    return abs(x) < 3650 and abs(y) < 4650 and abs(x) + abs(y) < 7400


def _decode(row):
    # The current 141 features already orient both teams toward positive Y.
    # Car velocity is absolute, while ball and other car positions are offsets.
    if (not isinstance(row, np.ndarray) or row.shape != (INPUTS,) or row.dtype.kind != "f"
            or not np.isfinite(row).all()):
        return None
    r = row[:133].tolist()
    if r[3] or r[8] or r[35:38] != [1, 0, 1]:
        return None
    x, y, z = (v * 5200 for v in r[19:22])
    vx, vy, vz = (v * 2300 for v in r[22:25])
    fx, fy, fz, ux, uy, uz = r[25:31]
    wx, wy, wz = (v * 6 for v in r[31:34])
    boost = r[34] * 100
    if (not _open_field(x, y) or not 7 < z < 40 or not 0 <= boost <= 100
            or abs(vz) > 138 or hypot(vx, vy, vz) > 2301
            or abs(hypot(fx, fy, fz) - 1) > .001 or abs(hypot(ux, uy, uz) - 1) > .001
            or abs(fx * ux + fy * uy + fz * uz) > .001 or uz < .98
            or hypot(wx, wy) > 1.5 or abs(wz) > 3.5
            or vx * fx + vy * fy < 120 or abs(fx * vy - fy * vx) > 190):
        return None

    dx, dy, dz = (v * 5200 for v in r[9:12])
    bx, by, bz = x + dx, y + dy, z + dz
    bv = tuple(v * 6000 for v in r[12:15])
    spin = tuple(v * 6 for v in r[15:18])
    gap = hypot(dx, dy)
    if (not _open_field(bx, by) or not 75 < bz < 122 or abs(bv[2]) > 120
            or hypot(*bv) > 2600 or hypot(*spin) > 6.01 or (not r[18] and hypot(*bv) > 50)
            or not 320 < gap < 2550 or dy < .34 * gap or fx * dx + fy * dy < .53 * gap
            or dy + 1.2 * bv[1] < -100):
        return None
    traffic = []
    for i in (38, 57, 76, 95, 114):
        if not r[i+18] or r[i+17]:
            continue
        ox, oy = r[i] * 5200, r[i+1] * 5200
        if hypot(ox - dx, oy - dy) < gap + 150 or hypot(ox, oy) < 260:
            return None
        traffic.append((x + ox, y + oy, r[i+3] * 2300, r[i+4] * 2300))

    # RocketSim takes the coordinate axes in columns. Preserve pitch, roll
    # and spin even on a flat approach.
    right = rs.Vec(uy * fz - uz * fy, uz * fx - ux * fz, ux * fy - uy * fx)
    rotation = rs.RotMat(rs.Vec(fx, fy, fz), right, rs.Vec(ux, uy, uz))
    car = rs.CarState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz), rot_mat=rotation,
                      ang_vel=rs.Vec(wx, wy, wz), boost=boost, is_on_ground=True,
                      wheels_with_contact=(True,) * 4, is_supersonic=hypot(vx, vy) >= 2200)
    ball = rs.BallState(pos=rs.Vec(bx, by, bz), vel=rs.Vec(*bv), ang_vel=rs.Vec(*spin))
    return car, ball, traffic


def _pursue(frame):
    car = frame.me
    dx, dy = frame.ball[0] - car.pos[0], frame.ball[1] - car.pos[1]
    speed = hypot(*car.vel[:2])
    lead = min(.8, max(0, hypot(dx, dy) - 130) / max(850, speed + 350))
    dx += frame.velocity[0] * lead
    dy += frame.velocity[1] * lead
    fx, fy = cos(car.yaw), sin(car.yaw)
    error = atan2(fx * dy - fy * dx, fx * dx + fy * dy)
    steer = max(-1., min(1., 3.7 * error - .19 * car.angular[2]))
    return Controls(throttle=1., steer=steer)


@dataclass(frozen=True, slots=True)
class _Result:
    tick: int  # first contact, zero on a miss
    speed: float  # ball speed toward the opposing goal
    alignment: float
    spent: float
    scored: bool


def _better(new, old):
    if new is None or old is None or not new.tick or new.spent > old.spent + 5:
        return False
    if new.scored or old.scored:
        return new.scored and not old.scored
    if new.tick > 128 or new.speed < 450 or new.alignment < .45:
        return False
    if not old.tick:
        # A missed touch may still leave a teammate's shot headed on goal.
        return new.speed >= old.speed - 70 and (old.speed < 450 or new.alignment >= old.alignment - .08)
    # Decline tradeoffs that depend on very small timing/heading differences.
    if (new.tick > old.tick + 2 or new.alignment < old.alignment - .04
            or new.speed < old.speed - 70):
        return False
    return (new.tick + 4 <= old.tick or new.speed >= old.speed + 120
            or new.alignment >= old.alignment + .08
            or (new.spent + 3 <= old.spent and new.tick <= old.tick and new.speed >= old.speed - 20))


class GroundVerifier:
    """One reusable isolated pitch per worker. No game or learner state is mutated."""

    def __init__(self):
        self.sim = Simulation(0, 1, reference=True)
        self._pads = self.sim._arena.get_boost_pads()
        self._inactive = rs.BoostPadState(cooldown=4., is_active=False)
        self._neutral = rs.CarControls()

    def _trial(self, state, first):
        car, ball, traffic = state
        sim = self.sim
        # A previous run's wheel state can affect the first step even after
        # set_state. Standardize it outside the measured interval.
        sim._arena.reset_kickoff(1)
        for player in sim._cars:
            player.set_controls(self._neutral)
        sim._arena.step(1)
        sim._begin(False)
        # A row contains only the nearest pads, so never assume free fuel.
        for pad in self._pads:
            pad.set_state(self._inactive)
        sim._arena.ball.set_state(ball)
        sim._cars[0].set_state(car)
        sim._cars[1].set_state(rs.CarState(pos=rs.Vec(-3600 if car.pos.x >= 0 else 3600, -3500, 17)))
        sim._observe()
        command = Controls(throttle=1., steer=float(first[0]), boost=bool(first[1]))
        tick = 0
        for _ in range(18):
            goal = sim.step_neural(command, _IDLE)
            frame = sim.frame(0)
            bx, by, _ = frame.ball
            x, y, _ = frame.me.pos
            if frame.scores[1] or sim.frame(1).touched or not _open_field(x, y):
                return None
            if not tick:
                if not _open_field(bx, by) or not frame.me.grounded:
                    return None
                # Actual players are absent from the counterfactual. Decline
                # close races and crossing paths instead of assuming they yield.
                t = frame.time
                margin = 275 + 500 * t * t
                for ox, oy, vx, vy in traffic:
                    px, py = ox + vx * t, oy + vy * t
                    if hypot(px - x, py - y) < margin or hypot(px - bx, py - by) < margin:
                        return None
                if frame.touched:
                    tick = sim._cars[0].get_state().ball_hit_info.tick_count_when_hit - sim._start
            # Allow at least two more decisions of coast after contact to
            # assess the outgoing direction. Stop instantly on a goal.
            if goal or (tick and sim._arena.tick_count - sim._start >= tick + 16):
                break
            command = _IDLE if tick else _pursue(frame)
        if goal and not tick:
            return None
        vx, vy, _ = frame.velocity
        speed = (vy * (5120 - by) - vx * bx) / max(1., hypot(bx, 5120 - by))
        return _Result(tick, speed if vy > 250 else 0., speed / max(1., hypot(vx, vy)),
                       car.boost - frame.me.boost, bool(frame.scores[0]))

    def verify(self, row, proposal, baseline) -> bool:
        """Approve a clear improvement in a pair of short, matched physics runs."""
        for action in (proposal, baseline):
            if (not isinstance(action, (tuple, list)) or len(action) != 2
                    or not isinstance(action[0], (int, float, np.integer, np.floating))
                    or isinstance(action[0], bool) or action[0] not in (-1, 0, 1)
                    or not isinstance(action[1], (bool, np.bool_))):
                return False
        if proposal[0] == baseline[0] and proposal[1] == baseline[1]:
            return False
        state = _decode(row)
        if state is None or ((proposal[1] or baseline[1]) and state[0].boost <= 0):
            return False
        new = self._trial(state, proposal)
        if new is None or not new.tick:
            return False
        return _better(new, self._trial(state, baseline))
