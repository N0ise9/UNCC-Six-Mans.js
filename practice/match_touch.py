"""Bounded first-touch forecasts from the driver's current observations only."""
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, dist, hypot, sin, tanh
from types import SimpleNamespace

import numpy as np

from arena import Controls
from match_attack import STRIKE, RUN
from match_execution import _HOLD, PACE, STEER
from match_outcomes import on_target
from neural_intercept import intercepts


WIDTH = 16
PLAYS = set(STRIKE) | set(RUN) | _HOLD | {"pass_play", "challenge", "hook_shot", "chip_shoot"}
COUNTS = ("touchPlans", "touchTrials", "touchPredictions", "touchShots", "touchKeeps")


@dataclass(slots=True)
class Forecast:
    command: Controls
    features: np.ndarray
    score: float
    tick: int


class Field:
    """One isolated single-car physics arena per process. No live simulation handle."""
    def __init__(self):
        from simulation import rs, _init_field
        _init_field()
        self.rs = rs
        self.refresh()

    def refresh(self):
        rs = self.rs
        self.arena = rs.Arena(rs.GameMode.SOCCAR)
        # Budget only fuel in the tank. No imaginary pickups between trials.
        empty = rs.BoostPadState()
        empty.is_active = False
        empty.cooldown = 1e5
        for pad in self.arena.get_boost_pads():
            pad.set_state(empty)
        self.uses = 0

    def prepare(self, f):
        rs, me = self.rs, f.me
        self.car = rs.CarState(pos=rs.Vec(*me.pos), vel=rs.Vec(*me.vel), boost=me.boost,
                               rot_mat=rs.Angle(me.yaw, me.pitch, me.roll).as_rot_mat(),
                               ang_vel=rs.Vec(*me.angular), is_on_ground=True,
                               wheels_with_contact=(True,)*4, is_supersonic=hypot(*me.vel) >= 2200.)
        self.ball = rs.BallState(pos=rs.Vec(*f.ball), vel=rs.Vec(*f.velocity),
                                 ang_vel=rs.Vec(*(f.spin or (0., 0., 0.))))

    def trial(self, command, ticks):
        return self.sequence(((ticks, command),))

    def sequence(self, steps, *, reject_goal=False):
        if self.uses >= 2048:
            self.refresh()
        self.uses += 1
        rs, arena = self.rs, self.arena
        # New body for each run. set_state alone leaves residual wheel impulses.
        car = arena.add_car(rs.Team.BLUE)
        try:
            car.set_state(self.car)
            arena.ball.set_state(self.ball)
            start = arena.tick_count
            if reject_goal:
                goals = arena.blue_score + arena.orange_score
            for ticks, command in steps:
                car.set_controls(rs.CarControls(throttle=command.throttle, steer=command.steer,
                                 pitch=command.pitch, yaw=command.yaw, roll=command.roll,
                                 boost=command.boost, jump=command.jump, handbrake=command.handbrake))
                arena.step(ticks)
                if reject_goal and arena.blue_score + arena.orange_score != goals:
                    return None
            state = car.get_state()
            info = state.ball_hit_info
            if not info.is_valid or info.tick_count_when_hit < start:
                return None
            ball = arena.ball.get_state()
            return (info.tick_count_when_hit-start, ball.pos.as_tuple(), ball.vel.as_tuple(),
                    state.pos.as_tuple(), state.vel.as_tuple())
        finally:
            arena.remove_car(car)


@lru_cache(maxsize=1)
def _field():
    return Field()


def _clip(x):
    return min(1., max(-1., x))


def clearance(f, point, velocity, seconds):
    """Rival's clearance along the outgoing ball path, including approach time."""
    bx, by, _ = point
    vx, vy, _ = velocity
    room = 1.
    for car in f.others:
        if car.team == f.me.team or car.demolished:
            continue
        # Compare closest approach in relative coordinates. Widen the block
        # radius to allow the rival to accelerate into the lane.
        dx = car.pos[0]+seconds*car.vel[0]-bx
        dy = car.pos[1]+seconds*car.vel[1]-by
        ux, uy = car.vel[0]-vx, car.vel[1]-vy
        dt = max(0., min(.62, -(dx*ux+dy*uy)/max(1., ux*ux+uy*uy)))
        reach = 175.+min(650., 770.*(seconds+dt)**2)
        room = min(room, (hypot(dx+dt*ux, dy+dt*uy)-reach)/550.)
    return max(-1., room)


def evaluate(f, result, ticks, key, destination, lead, weights, command):
    tick, ball, vel, car, speed = result
    d = f.me.direction
    x, y, z = ball
    vx, vy, vz = vel
    outgoing = SimpleNamespace(ball=ball, velocity=vel)
    if on_target(outgoing, 1-f.me.team) or y*d < -5100:
        return None
    length = max(1., hypot(vx, vy))
    depth = max(1., 5120.-y*d)
    aim = (vy*d*depth-vx*x)/(length*hypot(x, depth))
    threat = on_target(outgoing, f.me.team)
    room = clearance(f, ball, vel, ticks/120.)
    gap = dist(ball, car)
    relative = dist(vel, speed)
    # A controlled outlet needs a real continuation, including vertical
    # separation. A ball sent over the roof or behind us is hard to recover.
    ahead = ((x-car[0])*speed[0]+(y-car[1])*speed[1])/max(1., hypot(*speed[:2]))
    keep = _clip(1.-max(0., relative-230.)/820.-max(0., gap-200.)/390.
                 -max(0., z-180.)/300.-max(0., 45.-ahead)/130.)
    forward = _clip(d*vy/1850.)
    effort = abs(command.steer)
    features = np.array((1., forward, aim, keep, room, threat, _clip(length/2000.), _clip(relative/1500.),
                         _clip(d*y/5100.), _clip(abs(x)/4000.), _clip(lead), _clip(vz/1100.),
                         float(command.boost), effort, _clip(gap/600.), _clip(ahead/300.)), np.float32)
    # Priority goes to clean shots. When the lane is blocked, keep the
    # ball within playing distance, or use the receiver the actor selected.
    value = (1.3*forward + .95*aim + .86*room + .60*keep - .1*effort
             + (.85*keep if lead > .20 else -.012*tick))
    if threat and d*vy > 450:
        value += 4.+1.4*room + min(1., d*vy/2600.)
    if key in _HOLD and lead > .25:
        value += 1.25*keep
    if key == "pass_play" and destination:
        dx, dy = destination[0]-x, destination[1]-y
        value += 1.7*(dx*vx+dy*vy)/(max(1., hypot(dx, dy))*length)
    # A small bounded adjustment, learned from the *actual* play that followed.
    value += .85*tanh(float(weights[0] @ features))
    return Forecast(command, features, value, tick)


def choose(f, key, action, destination, adjustment, weights, counts):
    """Compare candidate contacts, then execute just the next motor interval."""
    me = f.me
    if (f.kickoff or not me.grounded or me.pos[2] > 35 or me.demolished or
            key not in PLAYS or action.jump or action.handbrake or abs(me.angular[2]) > 3.2
            or abs(me.pitch)+abs(me.roll) > .21 or f.ball[2] > 360
            or f.ball[1]*me.direction < -1000):
        return None
    dx, dy = f.ball[0]-me.pos[0], f.ball[1]-me.pos[1]
    gap = hypot(dx, dy)
    if not 130 < gap < 1550:
        return None
    hits = intercepts(f)
    eta = hits[me.id].time
    if eta > .45 or hits[me.id].point[2] > 168:
        return None
    lead = min((h.time for h in hits.values() if h.car.team != me.team), default=3.)-eta
    if lead < .1:
        return None
    c, s = cos(me.yaw), sin(me.yaw)
    tx, ty = hits[me.id].point[:2]
    ux, uy = tx-me.pos[0], ty-me.pos[1]
    ahead, side = ux*c+uy*s, uy*c-ux*s
    if ahead < 80 or abs(side) > ahead*.95:
        return None
    # Recheck every 1/15 s as the other players move. The forecast is a
    # local comparison, never an instruction to follow a fixed open-loop run.
    ticks = min(65, max(14, round(eta*120)+13))
    field = _field()
    field.prepare(f)
    bias = .16*adjustment[STEER] if adjustment is not None else 0.
    steer = _clip(3.*atan2(side, ahead)-.24*me.angular[2]+bias)
    fast = me.boost > 1 and not f.touched and hypot(*me.vel) < 2180 and abs(steer) < .8
    speed = 1. if adjustment is None else min(1., .93+.3*adjustment[PACE])
    commands = [action, Controls(1., steer, boost=fast), Controls(speed, steer)]
    for offset in (-.32, .32, -.8, .8):
        commands.append(Controls(1., _clip(steer+offset), boost=fast))
    if lead > .15:
        commands.extend((Controls(0., steer), Controls(-1., steer)))
    best = None
    for command in dict.fromkeys(commands):
        counts["touchTrials"] += 1
        trial = field.trial(command, ticks)
        if trial is None or trial[0]/120. > eta+lead+.12:
            continue
        option = evaluate(f, trial, ticks, key, destination, lead, weights, command)
        if option and (best is None or option.score > best.score):
            best = option
    if best is not None:
        counts["touchPlans"] += 1
    return best


class Feedback:
    """Assign one label to each executed forecast using the match scorekeeper."""
    def __init__(self, counts):
        self.counts = counts
        self.rows = []
        self.pending = {}

    def contact(self, tick, proposal):
        # Require a real impact during the command we actually executed.
        # A prediction from a discarded approach is not an example.
        if proposal is not None and proposal.tick < 16:
            self.pending[tick] = proposal.features

    def confirm(self, tick, shot=False):
        self._finish(tick, "touchShots" if shot else "touchKeeps")

    def _finish(self, tick, outcome=None):
        features = self.pending.pop(tick, None)
        if features is not None:
            self.counts["touchPredictions"] += 1
            if outcome:
                self.counts[outcome] += 1
            self.rows.append((features, float(bool(outcome))))

    def expire(self, tick, ended):
        # The scorekeeper's longest attribution window is 42 intervals.
        # Discard right-censored attempts at the simulation time limit.
        if ended:
            for start in tuple(self.pending):
                self._finish(start)
        else:
            self._finish(tick-42)
