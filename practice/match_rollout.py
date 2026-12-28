"""Short, uninterrupted RocketSim scrimmages. The policies never receive the start type."""
from collections import Counter
from dataclasses import replace
from math import dist, hypot
from time import perf_counter

import numpy as np

from academy_suite import ORDER
from arena import Controls
from controller import Controller
from match_context import measure
from match_policy import WIDTH, choose, goal_lane, read
from neural_kickoff import kickoff_role
from simulation import Simulation

MOTOR_HZ, CONTROL_HZ = 15, 120
STARTS = ("kickoff", "attack", "defend", "midfield", "loft", "transition")
COUNTS = ("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst", "touches",
          "shots", "saves", "boostPickups", "decisions", "actions", "chains", "openTouches",
          "teamPlays", "doubleCommits", "driveGoals", "longDecisions",
          "controlTicks", "brakeRequests", "brakeTicks")


def reset(sim, start):
    sim.reset(start if start in STARTS[:4] else "midfield")
    if start in ("loft", "transition"):
        from RocketSim import Vec
        rng = sim._random
        ball = sim._arena.ball.get_state()
        side = rng.choice([-1, 1])
        ball.pos = Vec(rng.uniform(-2700, 2700), rng.uniform(-1800, 1800),
                       rng.uniform(350, 900) if start == "loft" else 115)
        ball.vel = Vec(rng.uniform(-1050, 1050), side*rng.uniform(750, 1750),
                       rng.uniform(100, 650) if start == "loft" else rng.uniform(-60, 240))
        sim._arena.ball.set_state(ball)
        sim._observe()


class Seat:
    def __init__(self, root, weights, rng):
        from match_skills import Skills
        self.motor = Skills(root/"academy", export=root/"match"/"skills")
        self.weights, self.rng = weights, rng
        self.rows = []
        self.clear()

    def clear(self):
        self.motor.reset(same_game=True)
        self.previous = self.key = self.opening = None
        self.left = 0
        self.danger = self.was_kickoff = False

    def drive(self, f, counts, skills):
        if f.me.demolished:
            self.clear()
            return Controls()
        # Keep the observation stream running even while a tactic is held.
        context = self.motor.observe(f)
        if self.motor.history.fresh:
            self.play_start = f.time
        if f.kickoff and self.opening is None:
            self.opening = kickoff_role(f)
        danger = goal_lane(f, 1-f.me.team)
        locked = self.motor.leap and 0 <= f.time-self.motor.leap[0] < .28
        if not locked and (self.left <= 0 or self.was_kickoff != f.kickoff or danger and not self.danger
                           or f.touched or (self.previous and dist(f.velocity, self.previous.velocity) > 1250)):
            obs = read(f, self.key, self.opening, self.previous, context=context)
            i, lp, v = choose(self.weights, obs, self.rng)
            if self.rng is not None:
                self.rows.append([obs.state, obs.bias, i, lp, v, 0., 0])
                measure(counts, context, f.time-self.play_start)
            self.key = ORDER[i]
            self.left = 3 if danger or f.touched else 5
            self.previous = f
            counts["decisions"] += 1
            skills[self.key] += 1
        self.left -= 1
        self.was_kickoff, self.danger = f.kickoff, danger
        return self.motor.act(f, self.key, observed=context)

    def credit(self, value):
        if self.rows:
            row = self.rows[-1]
            row[5] += (.992 ** row[6])*value
            row[6] += 1


class MatchTeam:
    """Also implements the team factory protocol for neural_match_probe.benchmark."""
    def __init__(self, home, weights, rng=None):
        self.home, self.weights, self.rng = home, weights, rng
        self.seats = []
        self.counts, self.skills = Counter(), Counter()

    def __call__(self, frames, reset):
        if not self.seats:
            self.seats = [Seat(self.home, self.weights, self.rng) for _ in frames]
        if reset:
            for seat in self.seats:
                seat.clear()
        commands = []
        for seat, f in zip(self.seats, frames, strict=True):
            start = perf_counter()
            commands.append(seat.drive(f, self.counts, self.skills))
            elapsed = perf_counter()-start
            self.counts["actions"] += 1
            self.counts["inference"] += elapsed
            seat.slow = elapsed > 1/CONTROL_HZ
            self.counts["longDecisions"] += int(seat.slow)
        return commands

    def correct(self, frames, side, commands):
        for i, seat in enumerate(self.seats):
            slot = 2*i+side
            start = perf_counter()
            commands[slot] = seat.motor.refine(frames[slot])
            if not seat.slow and perf_counter()-start > 1/CONTROL_HZ:
                self.counts["longDecisions"] += 1
                seat.slow = True


class Opponent:
    def __init__(self, style):
        self.style = style

    def __call__(self, frames, reset):
        if reset:
            self.drivers = [Controller() for f in frames]
        result = []
        for driver, f in zip(self.drivers, frames, strict=True):
            first = min(frames, key=lambda other: dist(other.me.pos, f.ball)).me.id
            tactic = "challenge" if f.kickoff or self.style == "rush" else "strike"
            if f.me.id != first and self.style != "rush":
                tactic = "cover"
            elif not f.kickoff and self.style == "patient" and f.ball[1]*f.me.direction < 0:
                tactic = "shadow"
            result.append(driver.drive(f, tactic))
        return result


def _pickup(arena, car, boost_pad, data):
    data[car.id] += 1


def _potential(f):
    d = f.me.direction
    # Reward territorial progress and controlling the next race. Use a
    # difference so parking near a goal cannot earn a stream of rewards.
    ours, theirs = dist(f.me.pos, f.ball), 13000.
    for c in f.others:
        if c.demolished:
            continue
        if c.team == f.me.team:
            ours = min(ours, dist(c.pos, f.ball))
        else:
            theirs = min(theirs, dist(c.pos, f.ball))
    return (.40*d*f.ball[1]/5200 + .14*d*f.velocity[1]/4500
            + .17*max(-1., min(1., (theirs-ours)/1700)))


def play(home, weights, opponent, size, side, start, seed, seconds, training):
    """One regulation window. Both policies see the same clock, score and cars."""
    sim = Simulation(seed, size, reference=not training, stable_pickups=not training)
    if not training and not sim.stable_pickups:
        raise RuntimeError("Cannot verify boost pickup order for the matched benchmark")
    rng = np.random.default_rng(seed) if training else None
    team = MatchTeam(home, weights, rng)
    if isinstance(opponent, str):
        if opponent == "Nexto":
            from neural_sparring import NextoTeam
            them = NextoTeam(home/"sparring"/"nexto", sim, range(1-side, size*2, 2))
        else:
            them = Opponent(opponent)
    else:
        them = MatchTeam(home, opponent)
    # Every Norm, including a frozen opponent, gets identical physics and
    # control timing. Non-Norm opponents keep their native inputs.
    frozen = isinstance(them, MatchTeam)
    slots = range(side, size*2, 2)
    controlled = tuple(range(2*size)) if frozen else tuple(slots)
    commands = [None]*(2*size)

    def refine(tick, frames):
        team.correct(frames, side, commands)
        if frozen:
            them.correct(frames, 1-side, commands)
        return commands

    counts = team.counts
    picked = Counter()
    sim._arena.set_boost_pickup_callback(_pickup, picked)
    fresh, last_team_touch = True, None
    score = [0, 0]
    ticks = seconds*MOTOR_HZ
    for tick in range(ticks):
        if fresh:
            reset(sim, start if tick == 0 else "kickoff")
            sim.brake_slots = controlled
            last_team_touch = None
        frames = [replace(sim.neural_frame(i, seconds-tick/MOTOR_HZ), scores=tuple(score))
                  for i in range(size*2)]
        ours = frames[side::2]
        first = ours[0]
        commands[side::2] = team(ours, fresh)
        commands[1-side::2] = them(frames[1-side::2], fresh)
        picked.clear()
        before = sim._arena.tick_count
        goal = sim.step_neural(*commands, refine=refine)
        counts["controlTicks"] += size*(sim._arena.tick_count-before)
        counts["brakeRequests"] += sum(sim.brake_requests[i] for i in slots)
        counts["brakeTicks"] += sum(sim.brake_ticks[i] for i in slots)
        after = [sim.frame(i) for i in range(size*2)]
        end = after[side]
        net = end.scores[side]-end.scores[1-side]
        score[0] += end.scores[0]
        score[1] += end.scores[1]
        their_touch = any(a.touched for a in after[1-side::2])
        if their_touch:
            last_team_touch = None
        shared = net*4. + (_potential(end) if not goal else 0.) - _potential(first)
        if tick == ticks-1:
            shared += 1.25*((score[side] > score[1-side]) - (score[side] < score[1-side]))
        commit = sum(dist(c.me.pos, first.ball)<730 and not c.me.demolished for c in ours) > 1
        counts["doubleCommits"] += int(commit)
        for i, (seat, f, a) in enumerate(zip(team.seats, ours, after[side::2], strict=True)):
            delta = shared - .008*commit
            if a.touched:
                counts["touches"] += 1
                counts["openTouches"] += int(not f.kickoff)
                shot = not their_touch and (net > 0 or (goal_lane(a, side) and
                        (not goal_lane(f, side) or (a.velocity[1]-f.velocity[1])*f.me.direction > 180)))
                save = goal_lane(f, 1-side) and not goal_lane(a, 1-side) and net >= 0
                counts["shots"] += int(shot)
                counts["saves"] += int(save)
                delta += .24*shot + .32*save + .07*max(-1., min(1., a.velocity[1]*f.me.direction/1200))
                if not f.kickoff and not their_touch:
                    if last_team_touch and tick-last_team_touch[0] <= 42:
                        earlier, slot, key = last_team_touch
                        if tick-earlier >= 3 and (slot != i or seat.key != key):
                            counts["chains"] += 1
                            counts["teamPlays"] += int(slot != i)
                            if (a.ball[1]-f.ball[1])*f.me.direction > 0:
                                delta += .045
                    last_team_touch = (tick, i, seat.key)
            if picked:
                pickups = picked.get(sim._cars[2*i+side].id, 0)
                counts["boostPickups"] += pickups
                delta += .015*pickups*(f.me.boost < 30 and not seat.danger)
            if a.me.demolished and not f.me.demolished:
                delta -= .14
            if a.me.grounded and not f.me.grounded and f.me.pos[2] > 20 and hypot(*a.me.vel)>850:
                delta += .015
            if a.me.boost < 1. and commands[side+2*i].boost:
                delta -= .001
            seat.credit(delta)
            counts["reward"] += delta/size
        if net > 0 and last_team_touch and tick-last_team_touch[0] < 90:
            counts["driveGoals"] += 1
        fresh = goal
    ours, theirs = score[side], score[1-side]
    counts["goalsFor"], counts["goalsAgainst"] = ours, theirs
    counts["games"] = 1
    counts["wins" if ours > theirs else "losses" if ours < theirs else "draws"] = 1
    return dict(counts=dict(counts), skills=dict(team.skills),
                trajectories=[s.rows for s in team.seats if s.rows])


def summarize(results):
    counts, skills = Counter(), Counter()
    longest = 0.
    for result in results:
        longest = max(longest, result["counts"].get("historySeconds", 0.))
        counts.update(result["counts"])
        skills.update(result["skills"])
    stats = dict(**{k: int(counts[k]) for k in COUNTS},
                controlHz=CONTROL_HZ, motorHz=MOTOR_HZ,
                decisionMs=round(1000*counts["inference"]/max(1, counts["actions"]), 3),
                reward=round(counts["reward"]/max(1, counts["games"]), 5),
                skills=dict(skills.most_common()))
    if counts["fieldDecisions"]:
        stats["observations"] = dict(inputs=WIDTH, decisions=counts["fieldDecisions"],
                                     allPads=counts["allPads"], projected=counts["projected"],
                                     playerHistory=counts["playerHistory"],
                                     longestHistorySeconds=round(longest, 3))
    return stats
