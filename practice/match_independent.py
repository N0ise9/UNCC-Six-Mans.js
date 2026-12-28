"""Independent action experiments with a protected, fixed reference controller."""
from collections import Counter
from random import Random

from match_creation import STARTS as BUILD
from match_rollout import FINISHES, STARTS

TOTALS = ("games", "decisions", "changed", "jumps", "boosts", "handbrakes",
          "goalsFor", "goalsAgainst", "shots", "saves", "touches", "ownGoalTouches")
TEST = ("games", "wins", "draws", "losses", *TOTALS[6:])
SECONDS = 12


def _sum(games, keys):
    c = Counter()
    for game in games:
        c.update(game["counts"])
    return {k: int(c[k]) for k in keys}


class Independent:
    """Keep all optimizer state, trajectories and exam scores outside normal PPO."""
    def __init__(self, report, model, state=None):
        from match_freedom import Learner
        from match_learn import export, frozen
        if state is None:
            if report.get("freedom") is not None:
                raise ValueError("Missing independent training checkpoint")
            self.foundation = frozen(model)
            report["freedom"] = dict(version=1, foundationGeneration=report["generation"],
                                     updates=0, totals=dict.fromkeys(TOTALS, 0), benchmark=None)
        else:
            self.foundation = state["foundation"]
            if (report["freedom"]["version"] != 1 or state["generation"] != report["freedom"]["foundationGeneration"]
                    or state["learner"]["steps"] != report["freedom"]["updates"]):
                raise ValueError("Inconsistent independent training checkpoint")
        self.report = report["freedom"]
        self.reference = export(self.foundation)
        from match_live import _validate
        _validate(self.reference)
        for w in self.reference:
            w.flags.writeable = False
        self.learner = Learner(next(model.parameters()).device, state and state["learner"])

    def state(self):
        return dict(generation=self.report["foundationGeneration"], foundation=self.foundation,
                    learner=self.learner.state())

    def practice(self, submit, generation):
        # Independent seed space, not shared with any held-out or main training
        # game. A rotating mix of modes and teams prevents role specialization.
        weights = self.learner.export()
        rng = Random((1 << 106) + generation)
        games = []
        for i in range(2):
            mode = 1+(generation+i) % 3
            pool = STARTS if i == 0 else (*STARTS, *BUILD, *FINISHES)
            games.append(submit(self.reference, weights, mode, rng.randrange(2), rng.choice(pool),
                                (1 << 106)+2*generation+i, SECONDS, True))
        return games

    def learn(self, futures):
        games = [work.result() for work in futures]
        paths = [path for game in games for path in game["paths"] if path]
        stats = _sum(games, TOTALS)
        metrics = self.learner.update(paths)
        if metrics["decisions"] != stats["decisions"]:
            raise ValueError("Unmatched raw control samples")
        self.report.update(updates=self.learner.steps, optimizer=metrics)
        for k in TOTALS:
            self.report["totals"][k] += stats[k]

    def compare(self, submit, generation):
        # A matched pair on both colors, in every mode. Neither controller
        # nor opponent gets to update until the complete set finishes.
        weights = self.learner.export()
        work = {"candidate": [], "reference": []}
        rng = Random((1 << 110)+generation)
        for mode in (1, 2, 3):
            start = rng.choice(STARTS)
            seed = (1 << 110)+4*generation+mode
            for side in (0, 1):
                for name, actor in (("candidate", weights), ("reference", None)):
                    work[name].append(submit(self.reference, actor, mode, side, start, seed, SECONDS, False))
        rows = {name: _sum([w.result() for w in jobs], TEST) for name, jobs in work.items()}
        if any(r["games"] != 6 or r["wins"]+r["draws"]+r["losses"] != 6 for r in rows.values()):
            raise ValueError("Incomplete independent control test")
        self.report["benchmark"] = dict(generation=generation, seconds=SECONDS, **rows)
