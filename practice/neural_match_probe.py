"""Short, read-only, side-swapped RocketSim matches outside the approval schedule."""
import argparse
from collections import Counter
from functools import partial
import json
from math import dist, hypot
from pathlib import Path

import torch

from neural_kickoff import TeamKickoff
from neural_live import MODE_FILES, driver_path, load_approved
from neural_model import NeuralTeam
from neural_play import threat
from neural_rollouts import rollout_actor
from neural_trials import _play
from policy import HOME
from simulation import Simulation


ROOT = HOME / "neural"
STARTS = ("kickoff", "midfield", "attack", "defend")


def _factory(model):
    """Freeze model inputs once. Give each match fresh player histories."""
    if isinstance(model, torch.nn.Module):
        model = model.state_dict()
    elif callable(model):
        return model
    # Tracing a fresh 15 Hz CPU actor must not move the caller's model or
    # advance its training RNG. Never deserialize an executable policy.
    with torch.random.fork_rng(devices=[]):
        actor = rollout_actor()
        actor.load_state_dict({k: torch.as_tensor(v) for k, v in model.items()}, strict=True)
    return partial(NeuralTeam, actor)


class _Side:
    def __init__(self, policy, totals, *, lan_kickoff=False):
        self.policy = policy
        self.totals = totals
        self.lan_kickoff = lan_kickoff

    def __call__(self, frames, reset):
        commands = self.policy(frames, reset)
        if self.lan_kickoff and len(frames) > 1:
            if reset:
                self.opening = {f.me.id: TeamKickoff() for f in frames}
            commands = [self.opening[f.me.id].apply(f, a) for f, a in zip(frames, commands, strict=True)]
            if isinstance(self.policy, NeuralTeam):
                # NeuralTeam remembers its proposed commands. Match NeuralSeat
                # by carrying the applied inputs into the next observation.
                for f, a in zip(frames, commands, strict=True):
                    history = self.policy.history[f.me.id]
                    self.policy.history[f.me.id] = (*history[:-1], a)
        for frame, cmd in zip(frames, commands, strict=True):
            if not frame.me.demolished:
                speed = hypot(*frame.me.vel)
                burning = int(cmd.boost and frame.me.boost > 0)
                self.totals["decisions"] += 1
                self.totals["speed"] += speed
                self.totals["boost"] += burning
                if frame.kickoff:
                    continue
                self.totals["open"] += 1
                self.totals["openSpeed"] += speed
                self.totals["openBurn"] += burning
                self.totals["openTank"] += frame.me.boost
                self.totals["empty"] += int(frame.me.boost < 1)
                if frame.me.grounded and frame.me.pos[2] < 45:
                    self.totals["floor"] += 1
                    self.totals["steering"] += int(cmd.steer != 0.)
        return commands

    def observe(self, before, after, steps, sole):
        """Award a useful contact only to a sole toucher changing the play."""
        c = self.totals
        direction = after.me.direction
        danger = threat(after, direction)
        c["pressure"] += steps * int(after.ball[1] * direction > 1700)
        c["threat"] += steps * int(danger > .15)
        if not sole or after.me.demolished:
            return
        c["touches"] += 1
        c["kickoffTouches"] += int(before.kickoff)
        c["highTouches"] += int(not after.me.grounded and after.me.pos[2] > 250)
        if dist(before.velocity, after.velocity) < 220:
            return
        shot = danger > .15 and danger - threat(before, direction) > .10
        save = threat(before, -direction) - threat(after, -direction) > .10
        forward = direction * after.velocity[1] > 300 and direction * (after.velocity[1] - before.velocity[1]) > 180
        c["shots"] += int(shot)
        c["useful"] += int(save or shot or forward)


def _summary(c):
    n = max(1, c["decisions"])
    active = max(1, c["open"])
    play = dict(decisions=c["open"], meanSpeed=round(c["openSpeed"]/active, 1),
                meanBoost=round(c["openTank"]/active, 1), emptyRate=round(c["empty"]/active, 4),
                boostRate=round(c["openBurn"]/active, 4), floorDecisions=c["floor"],
                floorSteerRate=round(c["steering"]/max(1, c["floor"]), 4),
                smallPickups=c["smallPickups"], largePickups=c["largePickups"],
                touches=c["touches"] - c["kickoffTouches"])
    return dict(openPlay=play, kickoffTouches=c["kickoffTouches"],
                touches=c["touches"], useful=c["useful"], highTouches=c["highTouches"],
                shots=c["shots"], threatSeconds=round(c["threat"]/60, 2),
                pressureSeconds=round(c["pressure"]/60, 2),
                meanSpeed=round(c["speed"]/n, 1), boostRate=round(c["boost"]/n, 4))


def _pickup(arena, car, boost_pad, data):
    # Use RocketSim events. Tank changes alone cannot identify a pad near
    # full boost or while the driver is using fuel.
    data.append((car.team, boost_pad.is_big))


def _match(sim, size, start, teams, seconds, clock, stop=None):
    elapsed, regulation, scores = 0, 60 * seconds, (0, 0)
    events = []
    sim._arena.set_boost_pickup_callback(_pickup, events)
    while elapsed < regulation:
        sim.reset(start if not elapsed else "kickoff")
        before = sim.frame(0)
        events.clear()
        for count, goal, touched in _play(sim, size, teams, stop, regulation-elapsed, elapsed, scores, 60*clock):
            elapsed += count
            if not before.kickoff:
                for team, big in events:
                    teams[team].totals["largePickups" if big else "smallPickups"] += 1
            events.clear()
            # _play pools contacts even on a partial decision at the whistle.
            sole = touched.index(True) if sum(touched) == 1 else None
            for team, policy in enumerate(teams):
                ours = sole is not None and sole % 2 == team
                policy.observe(before, sim.frame(sole if ours else team), count, ours)
            before = sim.frame(0)
        if goal:
            scores = tuple(a + b for a, b in zip(scores, before.scores, strict=True))
    return scores


def benchmark(candidate, opponent=None, *, sizes=(1, 2, 3), pairs=6, seconds=15, seed=82271, clock=None,
              nexto=None, lan_kickoff=False, stop=None):
    """Play each fixed start in both colors, counting draws at the time limit.

    Accept an Agent, its state dictionary, exported tensors or a zero-argument
    team-policy factory. Pressure is time in the attacking third. Useful
    touches are a proxy for shots, saves and forward progress. Short matches
    can have many draws and do not represent the promotion test. Set clock=300
    to show both policies the start of regulation during a shorter trial.
    lan_kickoff applies live team kickoff assignments on the candidate side
    only. Open play excludes all decisions up to and including kickoff impact.
    """
    sizes = tuple(sizes)
    if clock is None:
        clock = seconds
    if (not sizes or any(type(n) is not int or n not in MODE_FILES for n in sizes)
            or any(type(n) is not int or n < 1 for n in (pairs, seconds)) or type(seed) is not int):
        raise ValueError("Use positive whole seconds and pairs and supported team sizes.")
    if type(clock) is not int or clock < seconds:
        raise ValueError("The initial match clock must cover the trial duration.")
    if nexto is not None and opponent is not None:
        raise ValueError("Choose one opponent")
    make_candidate = _factory(candidate)
    fixed = _factory(opponent) if opponent is not None else None
    rows = []
    for size in sizes:
        generation, make_opponent = None, fixed
        if nexto is None and fixed is None:
            generation, weights = load_approved(driver_path(ROOT / MODE_FILES[size]), size)
            make_opponent = _factory(weights)
        ours, theirs, results = Counter(), Counter(), Counter()
        for index in range(pairs):
            key = f"match-probe-v1/{seed}/{size}/{index}"
            pair_diff = 0
            for side in (0, 1):
                sim = Simulation(key, size, reference=True)
                if nexto is not None:
                    from neural_sparring import NextoTeam
                    rival = NextoTeam(nexto, sim, range(1 - side, 2 * size, 2))
                else:
                    rival = make_opponent()
                teams = [_Side(make_candidate(), ours, lan_kickoff=lan_kickoff), _Side(rival, theirs)]
                if side:
                    teams.reverse()
                score = _match(sim, size, STARTS[index % len(STARTS)], teams, seconds, clock, stop)
                a, b = score[side], score[1-side]
                results["goalsFor"] += a
                results["goalsAgainst"] += b
                results["wins" if a > b else "losses" if b > a else "draws"] += 1
                pair_diff += a-b
            results["pairWins" if pair_diff > 0 else "pairLosses" if pair_diff < 0 else "pairDraws"] += 1
        rows.append(dict(size=size, pairs=pairs, games=2*pairs, seconds=seconds, clock=clock, opponentGeneration=generation,
                         wins=results["wins"], draws=results["draws"], losses=results["losses"],
                         goalsFor=results["goalsFor"], goalsAgainst=results["goalsAgainst"],
                         pairWins=results["pairWins"], pairDraws=results["pairDraws"], pairLosses=results["pairLosses"],
                         candidate=_summary(ours), opponent=_summary(theirs)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=driver_path(ROOT / "exhibition.npz"))
    rival = parser.add_mutually_exclusive_group()
    rival.add_argument("--opponent", type=Path, help="Optional frozen general-purpose opponent .npz")
    rival.add_argument("--nexto", action="store_true", help="Use the installed offline Nexto opponent")
    parser.add_argument("--lan-kickoff", action="store_true", help="Apply LAN team kickoffs to the candidate only")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--seconds", type=int, default=15)
    parser.add_argument("--clock", type=int, help="Initial game clock in seconds (defaults to trial duration)")
    parser.add_argument("--seed", type=int, default=82271)
    args = parser.parse_args()
    torch.set_num_threads(1)
    generation, model = load_approved(args.export)
    other, rival = load_approved(args.opponent) if args.opponent else ("Nexto" if args.nexto else None, None)
    rows = benchmark(model, rival, sizes=args.sizes, pairs=args.pairs, seconds=args.seconds,
                     seed=args.seed, clock=args.clock, nexto=HOME / "sparring" / "nexto" if args.nexto else None,
                     lan_kickoff=args.lan_kickoff)
    print(json.dumps(dict(generation=generation, opponent=other, seed=args.seed, lanKickoff=args.lan_kickoff, rows=rows)))
