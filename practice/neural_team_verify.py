"""Independent, paired RocketSim check for short multi-car ground plans."""
from math import atan2, hypot

import numpy as np
import RocketSim as rs

from neural_features import INPUTS
from simulation import Simulation


def _decode(row, *, replay=False):
    """Restore one complete normalized team start. The learner attacks +Y."""
    if (not isinstance(row, np.ndarray) or row.shape != (INPUTS,) or row.dtype.kind != "f"
            or not np.isfinite(row).all()):
        return None
    r = row[:133].tolist()
    sizes = (0., .5, 1.) if replay else (.5, 1.)
    if r[3] or r[8] or r[4] not in sizes or r[18] not in (0., 1.):
        return None
    size = 1 + int(2 * r[4])
    if (abs(r[5] - size/3) > 1e-6 or (size <= 2 and (r[75] or r[132]))
            or (size == 1 and (r[56] or r[113]))):
        return None
    origin = tuple(5200*v for v in r[19:22])
    bx, by, bz = (a + v*5200 for a, v in zip(origin, r[9:12]))
    velocity = tuple(v*6000 for v in r[12:15])
    spin = tuple(v*6 for v in r[15:18])
    # The approximate GPU ground search requires a rolling ball. Replay
    # comparisons run both low bounces and rolls entirely inside RocketSim.
    height, vertical = (450, 850) if replay else (140, 210)
    if (abs(bx) >= 3650 or abs(by) >= 4630 or not 75 < bz < height or abs(velocity[2]) > vertical
            or hypot(*velocity) > 3301 or hypot(*spin) > 6.01 or (not r[18] and hypot(*velocity) > 50)):
        return None
    ball = rs.BallState(pos=rs.Vec(bx, by, bz), vel=rs.Vec(*velocity), ang_vel=rs.Vec(*spin))
    cars = []
    # Observations group allies first. Simulation alternates Blue, Orange.
    for i in (19, 76, 38, 95, 57, 114)[:2 * size]:
        if r[i+16:i+19] != [1., 0., 1.]:
            return None
        x, y, z = origin if i == 19 else (a + v*5200 for a, v in zip(origin, r[i:i+3]))
        vx, vy, vz = (v*2300 for v in r[i+3:i+6])
        fx, fy, fz, ux, uy, uz = r[i+6:i+12]
        angular = tuple(v*6 for v in r[i+12:i+15])
        boost = r[i+15]*100
        if (abs(x) >= 3900 or abs(y) >= 4900 or abs(x) + abs(y) >= 7600 or not 7 < z < 40
                or not 0 <= boost <= 100 or abs(vz) > 200 or hypot(vx, vy, vz) > 2301
                or hypot(*angular) > 5.6 or uz < .98 or abs(hypot(fx, fy, fz) - 1) > .001
                or abs(hypot(ux, uy, uz) - 1) > .001 or abs(fx*ux + fy*uy + fz*uz) > .001
                or hypot(x - bx, y - by) < 165
                or any(hypot(x - c.pos.x, y - c.pos.y) < 160 for c in cars)):
            return None
        right = rs.Vec(uy*fz - uz*fy, uz*fx - ux*fz, ux*fy - uy*fx)
        rotation = rs.RotMat(rs.Vec(fx, fy, fz), right, rs.Vec(ux, uy, uz))
        cars.append(rs.CarState(pos=rs.Vec(x, y, z), vel=rs.Vec(vx, vy, vz), rot_mat=rotation,
                                ang_vel=rs.Vec(*angular), boost=boost, is_on_ground=True,
                                wheels_with_contact=(True,) * 4, is_supersonic=hypot(vx, vy) >= 2200))
    return cars, ball


def _arrival(car, ball):
    dx, dy = ball.pos.x - car.pos.x, ball.pos.y - car.pos.y
    distance = max(1., hypot(dx, dy))
    nose = car.rot_mat.forward
    facing = (dx*nose.x + dy*nose.y) / distance
    closing = (dx*car.vel.x + dy*car.vel.y) / distance
    return distance / (1100 + .33*max(0., closing)) + .35*(1 - facing)


def _respond(car, ball, direction, role, eta):
    """One chaser per side. Leave a passing lane and a deeper defender."""
    bx, by = ball.pos.x, ball.pos.y
    if role == 0:
        t = min(.9, eta*.75)
        tx, ty = bx + t*ball.vel.x, by + t*ball.vel.y
    else:
        tx = .32*bx + (-1250 if bx >= 0 else 1250) if role == 1 else .24*bx
        ty = max(-4600, min(4600, by - direction*(1500 if role == 1 else 2900)))
    dx, dy = tx - car.pos.x, ty - car.pos.y
    nose = car.rot_mat.forward
    error = atan2(nose.x*dy - nose.y*dx, nose.x*dx + nose.y*dy)
    steer = max(-1., min(1., 3.2*error - .18*car.ang_vel.z))
    gap = hypot(dx, dy)
    return rs.CarControls(throttle=0. if role and gap < 550 else 1., steer=steer,
                          boost=abs(error) < .24 and gap > 900 and hypot(car.vel.x, car.vel.y) < 2170)


def _shot(ball, direction):
    speed = direction*ball.vel.y
    if speed < 350:
        return 0.
    t = max(0., 5120 - direction*ball.pos.y) / speed
    if t > 2.5 or ball.pos.z + t*(ball.vel.z - 325*t) > 550:
        return 0.
    margin = 900 - abs(ball.pos.x + t*ball.vel.x)
    return min(1., max(0., margin/350)) / (1 + .5*t)


def _outlook(cars, ball, crowd):
    """Credit team control, coverage and territory without paying for chasing."""
    race = [_arrival(car, ball) for car in cars]
    advantage = min(race[1::2]) - min(race[::2])
    cover = max(max(0., min(1., (ball.pos.y - car.pos.y)/850)) *
                max(0., min(1., (3200 - abs(car.pos.x))/1500)) for car in cars[::2])
    danger = _shot(ball, -1)
    value = (ball.pos.y/4900 + ball.vel.y/4800 + .32*max(-1., min(1., advantage))
             + .23*cover - .26*crowd + .55*_shot(ball, 1) - .8*danger)
    return value, danger


def _valid(action):
    return (isinstance(action, (tuple, list)) and len(action) == 2
            and isinstance(action[0], (int, float, np.integer, np.floating))
            and not isinstance(action[0], bool) and action[0] in (-1, 0, 1)
            and isinstance(action[1], (bool, np.bool_)))


class TeamVerifier:
    """Reuse isolated pitches. Both alternatives have the same reactive policies."""
    def __init__(self, sizes=(2, 3)):
        self.fields = {}
        for size in sizes:
            sim = Simulation(0, size, reference=True)
            self.fields[size] = sim, sim._arena.get_boost_pads()
        self.inactive = rs.BoostPadState(cooldown=4., is_active=False)

    def _trial(self, state, action, first_ticks=24):
        cars, ball = state
        sim, pads = self.fields[len(cars)//2]
        arena = sim._arena
        # Setting car state alone leaves a small steering bias from the
        # previous trial. Recreate the car bodies and reuse the heavy pitch.
        # Disable uncertain boost pickups for both alternatives.
        for player in sim._cars:
            arena.remove_car(player)
        sim._cars = [arena.add_car(t) for t in (rs.Team.BLUE, rs.Team.ORANGE) * (len(cars)//2)]
        sim._begin(False)
        for pad in pads:
            pad.set_state(self.inactive)
        for player, car in zip(sim._cars, cars, strict=True):
            player.set_state(car)
        arena.ball.set_state(ball)
        initial = cars[0].boost
        crowd = 0
        # 24 physics ticks = three 15 Hz decisions, matching the GPU proposal.
        for turn in range(8):
            times = [_arrival(car, ball) for car in cars]
            for side in (0, 1):
                order = sorted(range(side, len(cars), 2), key=times.__getitem__)
                for role, i in enumerate(order):
                    if turn == 0 and i == 0:
                        controls = rs.CarControls(throttle=1., steer=float(action[0]), boost=bool(action[1]))
                    else:
                        controls = _respond(cars[i], ball, 1 - 2*side, role, times[i])
                    sim._cars[i].set_controls(controls)
            arena.step(first_ticks if turn == 0 else 24)
            if arena.blue_score != sim._scores[0]:
                return 1, 0., 0.
            if arena.orange_score != sim._scores[1]:
                return -1, 0., 1.
            cars = [player.get_state() for player in sim._cars]
            ball = arena.ball.get_state()
            me = cars[0].pos
            crowd += any(hypot(c.pos.x - me.x, c.pos.y - me.y) < 480 for c in cars[2::2])
        value, danger = _outlook(cars, ball, crowd/8)
        return 0, value - .002*(initial - cars[0].boost), danger

    def verify(self, row, proposal, baseline) -> bool:
        if (not _valid(proposal) or not _valid(baseline)
                or (proposal[0] == baseline[0] and proposal[1] == baseline[1])):
            return False
        state = _decode(row)
        if state is None or ((proposal[1] or baseline[1]) and state[0][0].boost <= 0):
            return False

        def improves(ticks, margin):
            goal, value, danger = self._trial(state, proposal, ticks)
            if goal < 0:
                return False
            old_goal, old_value, old_danger = self._trial(state, baseline, ticks)
            if goal or old_goal:
                return goal > old_goal
            return danger <= old_danger + .03 and value > old_value + margin

        # The GPU holds a plan for three decisions. Supervision labels
        # only one, so the gain must survive handing control back at 8 ticks.
        # Require the full margin on the plan and a positive gain beyond
        # the search's noise floor on the shorter, single-decision check.
        return improves(24, .10) and improves(8, .01)
