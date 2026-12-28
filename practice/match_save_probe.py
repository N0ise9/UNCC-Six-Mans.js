"""Read-only, mirrored RocketSim test of Phase 2 responses to incoming shots."""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from dataclasses import dataclass
import json
from math import atan2, cos, dist, pi, sin
from random import Random

from arena import Controls
from match_live import load
from match_policy import goal_lane
from match_rollout import MatchTeam
from policy import HOME
from simulation import Simulation, _init_field, rs


@dataclass(frozen=True)
class Shot:
    seed: int
    size: int
    side: int
    ball: tuple
    velocity: tuple
    defenders: tuple
    goal_tick: int
    goal_height: float
    shooter: tuple | None = None

    @property
    def groups(self):
        _, y, _, speed, boost, spin = self.defenders[0]
        return (f"{self.size}v{self.size}", ("blue", "orange")[self.side],
                "high" if self.goal_height > 300 else "low",
                "inside" if abs(y) >= 5120 else "outside",
                "cross" if abs(self.velocity[0]) > 1400 else "direct",
                "lowBoost" if boost < 20 else "boost",
                "close" if self.goal_tick < 96 else "long" if self.goal_tick > 150 else "mid",
                "turning" if spin else "moving" if speed else "stationary")


def _line_up(car, ball, shooter):
    yaw, speed, run = shooter
    c, s = cos(yaw), sin(yaw)
    car.set_state(rs.CarState(pos=rs.Vec(ball[0]-run*c, ball[1]-run*s, 17.),
                               vel=rs.Vec(speed*c, speed*s, 0.), boost=0.,
                               rot_mat=rs.Angle(yaw=yaw).as_rot_mat()))


def _unopposed(side, ball, velocity, shooter=None):
    # No goal proxy, defender, policy, reset or stationary blocker.
    arena = rs.Arena(rs.GameMode.SOCCAR)
    arena.ball.set_state(rs.BallState(pos=rs.Vec(*ball), vel=rs.Vec(*velocity)))
    if shooter:
        car = arena.add_car(rs.Team.BLUE if side else rs.Team.ORANGE)
        _line_up(car, ball, shooter)
        car.set_controls(rs.CarControls(throttle=1.))
    for tick in range(1, 421 if shooter else 301):
        arena.step(1)
        if arena.blue_score or arena.orange_score:
            if (arena.blue_score, arena.orange_score)[1-side]:
                return tick, arena.ball.get_state().pos.z
            return


def _pair(seed, size, pattern):
    # One free shot with the opponents out of play. The other defending
    # cars start wide or upfield and act through the normal team policy.
    rng = Random(seed)
    u = rng.uniform
    high, cross = pattern % 2, (pattern//2) % 2
    inside, low_fuel = (pattern//4) % 2, (pattern//8) % 2
    for _ in range(80):
        t = u(*((.44, .75), (.85, 1.19), (1.3, 1.92))[pattern % 3])
        wing = rng.choice((-1, 1))
        target = wing*u(60, 735)
        vx = wing*u(1500, min(2350, 3500/t)) if cross else u(-570, 570)
        vy = -u(1470, 2720)
        z = u(270, 790) if high else u(94, 205)
        vz = ((u(345, 490) if high else u(107, 230))-z+325*t*t)/t
        if not high and rng.random() < .5:
            z, vz = 94., u(-60, 60)
        lead = t*(1.-.015*t)
        bx, by = target-vx*lead, -5220-vy*lead
        gx = u(-630, 630)
        gy = -u(5160, 5460) if inside else -u(4210, 5080)
        state = (pattern//3) % 3
        speed = 0. if not state else u(360, 1270)
        spin = rng.choice((-1, 1))*u(.6, 2.7) if state == 2 else 0.
        yaw = atan2(by-gy, bx-gx) + (u(-.42, .42) if not spin else -1.1*spin)
        cars = [(gx, gy, yaw, speed, u(0., 16.) if low_fuel else u(31., 96.), spin)]
        for i in range(1, size):
            x, y = (wing if i == 1 else -wing)*u(1550., 2850.), u(-4050., -2200.)
            cars.append((x, y, atan2(-4950.-y, -x)+u(-.7, .7), u(450, 1600), u(4, 75), 0.))
        if any(dist((x, y, 17.), (bx, by, z)) < 455. for x, y, *_ in cars):
            continue
        pair = []
        for side, d in enumerate((1, -1)):
            ball, velocity = (d*bx, d*by, z), (d*vx, d*vy, vz)
            goal = _unopposed(side, ball, velocity)
            if not goal or (goal[1] > 300) != high:
                break
            defenders = tuple((d*x, d*y, angle+side*pi, speed, fuel, spin)
                              for x, y, angle, speed, fuel, spin in cars)
            pair.append(Shot(seed, size, side, ball, velocity, defenders, *goal))
        if len(pair) == 2:
            return pair
    raise RuntimeError(f"Could not generate a scoring pair for seed {seed}.")


def _approach(rng, case, size):
    """Include the run-up. The opponent must score on both unguarded nets."""
    u = rng.uniform
    x, y = u(-1350., 1350.), u(-3550., -1550.)
    yaw = atan2(-5120.-y, u(-660., 660.)-x)
    speed, run = u(980., 1750.), u(460., 1120.)
    gx, gy = u(-1020., 1020.), u(-5320., -3900.)
    cars = [(gx, gy, atan2(y-gy, x-gx)+u(-1.45, 1.45), u(0., 680.), u(0., 65.), 0.)]
    for i in range(1, size):
        cars.append(((1 if i == 1 else -1)*u(1800., 2750.), u(-4400., -2600.),
                     u(0., 6.), u(250., 1450.), u(8., 69.), 0.))
    pair = []
    for side, d in enumerate((1, -1)):
        ball, velocity = (d*x, d*y, 93.), (0., 0., 0.)
        shooter = yaw+side*pi, speed, run
        goal = _unopposed(side, ball, velocity, shooter)
        if not goal:
            return ()
        defenders = tuple((d*xx, d*yy, a+side*pi, s, b, q) for xx, yy, a, s, b, q in cars)
        pair.append(Shot(case, size, side, ball, velocity, defenders, *goal, shooter))
    return pair


def scenarios(count=120, seed=47215, *, approach=False):
    """Return verified shots only, in complete groups of six for both colors and all modes."""
    if count < 1:
        raise ValueError("At least one shot is required")
    _init_field()
    rng = Random(seed)
    shots = []
    if approach:
        total = 6*((count+5)//6)
        for case in range(10*total):
            shots.extend(_approach(rng, case, 1+len(shots)//2%3))
            if len(shots) == total:
                return tuple(shots)
        raise RuntimeError("Could not generate enough mirrored shooting approaches")
    for batch in range((count+5)//6):
        for size in range(1, 4):
            shots.extend(_pair(rng.getrandbits(64), size, batch+5*(size-1)))
    return tuple(shots)


def _field(shot):
    sim = Simulation(shot.seed, shot.size, reference=True, stable_pickups=True)
    if not sim.stable_pickups:
        raise RuntimeError("Cannot verify pickup ordering")
    sim._begin(False)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(*shot.ball), vel=rs.Vec(*shot.velocity)))
    d = 1-2*shot.side
    slots = range(shot.side, 2*shot.size, 2)
    for i, (slot, car) in enumerate(zip(slots, shot.defenders, strict=True)):
        x, y, yaw, speed, boost, spin = car
        sim._cars[slot].set_state(rs.CarState(pos=rs.Vec(x, y, 17.), boost=boost,
            vel=rs.Vec(speed*cos(yaw), speed*sin(yaw), 0.), rot_mat=rs.Angle(yaw=yaw).as_rot_mat(),
            ang_vel=rs.Vec(0., 0., spin)))
        sim._cars[slot ^ 1].set_state(rs.CarState(pos=rs.Vec(d*(i-1)*2600, d*3850, 17.)))
    if shot.shooter:
        _line_up(sim._cars[1-shot.side], shot.ball, shot.shooter)
    sim._observe()
    sim.brake_slots = slots
    return sim


@dataclass(frozen=True)
class Result:
    shot: Shot
    touched: bool
    conceded: bool
    late: bool
    saved: bool
    ticks: int


def play(shot, team):
    sim = _field(shot)
    side = shot.side
    commands = [Controls()]*(2*shot.size)
    if shot.shooter:
        commands[1-side] = Controls(1.)

    def refine(_, frames):
        team.correct(frames, side, commands)
        return commands

    touched = False
    # Keep playing after contact. A later own goal or rebound still counts.
    while sim._arena.tick_count-sim._start < shot.goal_tick+360:
        frames = [sim.neural_frame(i) for i in sim.brake_slots]
        commands[side::2] = team(frames, sim._arena.tick_count == sim._start)
        goal = sim.step_neural(*commands, refine=refine)
        touched |= any(sim.frame(i).touched for i in sim.brake_slots)
        if goal:
            break
    ticks = sim._arena.tick_count-sim._start
    end = sim.frame(side)
    conceded = bool(end.scores[1-side])
    # Do not reward merely slowing an incoming shot through the end of the window.
    saved = touched and not conceded and not goal_lane(end, 1-side)
    return Result(shot, touched, conceded, conceded and ticks > shot.goal_tick+24, saved, ticks)


def evaluate(cases, weights, team_factory=MatchTeam, *, home=HOME):
    """Supply the same immutable scenarios and policy weights to each controller."""
    return [play(shot, team_factory(home, weights)) for shot in cases]


def summarize(rows):
    groups = {"all": []}
    for row in rows:
        groups["all"].append(row)
        for name in row.shot.groups:
            groups.setdefault(name, []).append(row)
    return {k: dict(shots=len(g), saves=sum(r.saved for r in g), touches=sum(r.touched for r in g),
                    conceded=sum(r.conceded for r in g), late=sum(r.late for r in g))
            for k, g in groups.items()}


def compare(before, after):
    gains = losses = 0
    for a, b in zip(before, after, strict=True):
        if a.shot != b.shot:
            raise ValueError("Cannot compare different shots")
        gains += int(b.saved and not a.saved)
        losses += int(a.saved and not b.saved)
    return dict(gains=gains, losses=losses, before=summarize(before), after=summarize(after))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--seed", type=int, default=47215)
    parser.add_argument("--approach", action="store_true", help="Start before the opponent's shot")
    args = parser.parse_args()
    generation, weights = load(HOME)
    shots = scenarios(args.count, args.seed, approach=args.approach)
    print(json.dumps(dict(generation=generation, seed=args.seed, approach=args.approach,
                          results=summarize(evaluate(shots, weights)))))
