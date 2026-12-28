"""Read-only Phase 2 attack benchmark against native-speed Nexto.

Example: python -B match_attack_probe.py --baseline 34817c7 --sizes 2 3
Each window ends at the first goal or timeout. Open play and generated
finishing opportunities have separate denominators. Neither team sees a
scenario label, metric, future frame, or the other controller's inputs.
"""
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import spec_from_loader
from io import BytesIO
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import tarfile

from match_live import load
from match_outcomes import Outcomes
from match_rollout import MatchTeam, MOTOR_HZ, reset, finishing_start
from neural_sparring import NextoTeam
from policy import HOME
from simulation import Simulation


BASELINE = "34817c7"
OPEN = ("attack", "defend", "midfield", "loft", "transition")
CONTESTED = ("cross", "cutback")


@dataclass(frozen=True)
class Case:
    size: int
    side: int
    seed: int
    start: str
    seconds: int

    @property
    def group(self):
        return "open" if self.start in OPEN else "contested"


def scenarios(rounds=1, sizes=(1, 2, 3), seed=934721, seconds=8, only="all"):
    if (rounds < 1 or seconds < 1 or not sizes or not set(sizes) <= {1, 2, 3}
            or len(set(sizes)) != len(sizes) or only not in ("all", "open", "contested")):
        raise ValueError("Invalid attack benchmark settings")
    # Subsets preserve the exact seeds of the full batch.
    rng = Random(seed)
    cases = []
    for _ in range(rounds):
        for size in (1, 2, 3):
            for start in OPEN + CONTESTED:
                number = rng.getrandbits(32)
                for side in (0, 1):
                    case = Case(size, side, number, start, seconds)
                    if size in sizes and only in ("all", case.group):
                        cases.append(case)
    return tuple(cases)


class Attacks:
    """One attack starts with an uncontested touch in the opponent's half.

    Track the next distinct contact, including unsuccessful continuations.
    Losing the next touch to a block does not necessarily imply a giveaway.
    The common match scorekeeper independently verifies shots and giveaways.
    """
    def __init__(self, side):
        self.side = side
        self.outcomes = Outcomes(side)
        self.counts = Counter()
        self.length = 0
        self.last = None
        self.first = True

    def close(self, reason):
        if self.length:
            self.counts[reason] += 1
            if reason == "opponentNext" and self.length == 1:
                self.counts["opponentAfterOne"] += 1
            if reason == "attackGoals" and self.length >= 2:
                self.counts["multiTouchGoals"] += 1
            self.length = 0

    def step(self, before, after, keys, tick):
        side, c = self.side, self.counts
        self.outcomes.step(before, after, keys, tick, c)
        f = after[side]
        ahead = f.me.direction*f.ball[1] > 0
        c["ticks"] += 1
        c["attackTicks"] += int(ahead)
        ours = [a.me.id for a in after[side::2] if a.touched]
        theirs = sum(a.touched for a in after[1-side::2])
        c["opponentTouches"] += theirs
        clean = len(ours) == 1 and not theirs
        if ours or theirs:
            if self.first:
                c["firstTouches"] += int(clean)
                self.first = False
            # Consecutive frames of one bumper pushing the ball are a
            # single event. A different car touching always breaks the hold.
            repeat = clean and self.last and self.last[0] == ours[0] and tick-self.last[1] < 3
            self.last = (ours[0], tick) if clean else None
            if clean and ahead and (not repeat or not self.length):
                self.length += 1
                c["attackTouches"] += 1
                c["attacks"] += int(self.length == 1)
                c["continuedAttacks"] += int(self.length == 2)
                c["threeTouchAttacks"] += int(self.length == 3)
        if f.scores[side]:
            self.close("attackGoals")
        elif theirs and not ours:
            self.close("opponentNext")
        elif ours and not clean:
            self.close("contestedEnds")
        elif not ahead:
            self.close("retreats")

    def finish(self, scores):
        self.close("unresolved")
        us, them = scores[self.side], scores[1-self.side]
        self.counts.update(windows=1, goalsFor=us, goalsAgainst=them,
                           wins=int(us > them), losses=int(us < them), draws=int(us == them))
        return self.counts


def play(case, team, home=HOME):
    sim = Simulation(case.seed, case.size, reference=True, stable_pickups=True)
    if not sim.stable_pickups:
        raise RuntimeError("Cannot verify matched boost pickup order")
    side, n = case.side, case.size*2
    if case.start in CONTESTED:
        finishing_start(sim, side, case.start)
    else:
        reset(sim, case.start)
    sim.brake_slots = tuple(range(side, n, 2))
    rival = NextoTeam(home/"sparring"/"nexto", sim, range(1-side, n, 2))
    stats = Attacks(side)
    commands = [None]*n

    def refine(_, frames):
        team.correct(frames, side, commands)
        return commands

    for tick in range(case.seconds*MOTOR_HZ):
        frames = [sim.neural_frame(i, case.seconds-tick/MOTOR_HZ) for i in range(n)]
        commands[side::2] = team(frames[side::2], tick == 0)
        commands[1-side::2] = rival(frames[1-side::2], tick == 0)
        goal = sim.step_neural(*commands, refine=refine)
        after = [sim.frame(i) for i in range(n)]
        stats.step(frames, after, [s.key for s in team.seats], tick)
        if goal:
            break
    return stats.finish(after[side].scores)


METRICS = ("windows", "wins", "draws", "losses", "goalsFor", "goalsAgainst",
           "shots", "createdShots", "buildupShots", "firstTouches", "touches", "opponentTouches",
           "attacks", "attackTouches", "continuedAttacks", "threeTouchAttacks",
           "defendersBeaten", "sustainedAttacks", "opponentNext", "opponentAfterOne",
           "contestedEnds", "retreats", "attackGoals", "multiTouchGoals", "unresolved",
           "giveaways", "retained", "completedPasses")


def summarize(results):
    groups = {}
    for case, row in results:
        for name in ("all", case.group, f"{case.size}v{case.size}.{case.group}"):
            groups.setdefault(name, Counter()).update(row)
    return {name: dict(**{k: int(c[k]) for k in METRICS},
                       attackHalfPct=round(100*c["attackTicks"]/c["ticks"], 2))
            for name, c in groups.items()}


class _Archive:
    """Import the fixed Git reference without checking out files or writing caches."""
    def __init__(self):
        data = subprocess.check_output(
            ["git", "archive", "--format=tar", BASELINE, "--", "match_*.py", "neural_kickoff.py"],
            cwd=Path(__file__).resolve().parent)
        with tarfile.open(fileobj=BytesIO(data)) as archive:
            self.files = {p.name[:-3]: archive.extractfile(p).read() for p in archive if p.isfile()}

    def find_spec(self, fullname, path, target=None):
        if fullname in self.files:
            return spec_from_loader(fullname, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__file__ = str(Path(__file__).with_name(module.__name__+".py"))
        exec(compile(self.files[module.__name__], module.__file__, "exec"), module.__dict__)


@contextmanager
def baseline_team():
    # Standalone, single-threaded probe. Keep the original simulation, starts,
    # Nexto and scorekeeper bound above. Only the controller is switched.
    source = _Archive()
    saved = {k: sys.modules.pop(k) for k in source.files if k in sys.modules}
    sys.meta_path.insert(0, source)
    try:
        from match_rollout import MatchTeam as Original
        yield Original
    finally:
        sys.meta_path.remove(source)
        for name in source.files:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def evaluate(cases, weights, factory=MatchTeam, *, home=HOME):
    return [(case, play(case, factory(home, weights), home)) for case in cases]


def benchmark(cases, baseline=False, *, home=HOME):
    cases = tuple(cases)
    generation, weights = load(home)
    for w in weights:
        w.setflags(write=False)
    report = dict(generation=generation, opponent="Nexto")
    if baseline:
        with baseline_team() as original:
            report[BASELINE] = summarize(evaluate(cases, weights, original, home=home))
    report["current"] = summarize(evaluate(cases, weights, home=home))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="?", const=BASELINE, choices=(BASELINE,))
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--sizes", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=934721)
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--only", choices=("all", "open", "contested"), default="all")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = scenarios(args.rounds, args.sizes, args.seed, args.seconds, args.only)
    print(json.dumps(dict(settings=vars(args), **benchmark(cases, args.baseline))))
