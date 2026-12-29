"""Independent controls with learned movement selection and recoverable coaching."""
from collections import Counter
from random import Random

from match_creation import STARTS as BUILD
from match_exchange import Exercise
from match_freedom import DirectLearner
from match_rollout import FINISHES, STARTS

PRIME = 6144
FADE = 256
SOURCES = ("varied", "replay", "retry", "lan")
RIVALS = ("protected", "standard", "Nexto", "self")
METRICS = ("games", "decisions", "wins", "draws", "losses", "goalsFor", "goalsAgainst",
           "shots", "saves", "touches", "ownGoalTouches", "jumps", "boosts", "handbrakes")


class Autonomy:
    """Keep direct trajectories and the optimizer independent of the older actor."""

    def __init__(self, device, report, generation, state=None):
        self.device = device
        if "autonomous" not in report:
            if state is not None:
                raise ValueError("Missing autonomous training report")
            report["autonomous"] = dict(
                version=1, started=generation, updates=0, ready=False, selected=False,
                initialExamples=0, initialTarget=PRIME, coachingUpdates=FADE,
                totals=dict.fromkeys(METRICS, 0), sources=dict.fromkeys(SOURCES, 0),
                rivals=dict.fromkeys(RIVALS, 0), exampleUses=0)
        self.report = r = report["autonomous"]
        if (r["version"] != 1 or r["ready"] != (state is not None)
                or not 0 <= r["updates"] <= generation-r["started"]
                or (not r["ready"] and r["updates"]) or (r["selected"] and not r["updates"])
                or state is not None and state["steps"] != r["updates"]):
            raise ValueError("Inconsistent autonomous checkpoint")
        self.learner = None if state is None else DirectLearner(device, state)
        self.positions = []
        self.corrections = []
        if state is not None and "movement" in state:
            self.enable_moves(None, None, state["movement"])
        # A restart during the first few batches simply recollects examples.
        # Only verified sequences persist. The bootstrap buffer stays in memory.
        self.examples = []
        if self.learner is None:
            r["initialExamples"] = 0

    def enable_moves(self, home, reference, saved=None):
        """Upgrade a trained driver without resetting its critic or Adam moments."""
        from match_moves import Strategy
        from match_retention import Retention
        car = self.learner
        if car.strategy is not None:
            return
        if saved is None:
            from match_launch_library import build
            car.launches = build(home, reference)
        else:
            if saved["version"] != 1:
                raise ValueError("Unknown movement checkpoint")
            car.launches = saved["launches"].detach().cpu().numpy().copy()
        car.memory = Retention(saved["memory"] if saved is not None else None)
        car.strategy = Strategy(self.device, saved["strategy"] if saved is not None else None)
        car.export()  # Validate shapes and control ranges before the first worker receives them.
        self._progress({})

    def _progress(self, metrics):
        r = self.report.setdefault("retention", {})
        r.update(self.learner.memory.report(), launches=len(self.learner.launches))
        for key in ("offered", "chosen", "runUps", "openPlay", "academy", "decisions", "interrupted",
                    "savedOffered", "savedStarted", "savedCompleted", "savedInterrupted",
                    "academyContinued", "directContinued"):
            r[key] = r.get(key, 0)+metrics.get(key, 0)

    def state(self):
        car = self.learner
        if car is None:
            return None
        state = car.state()
        if car.strategy is not None:
            import torch
            state["movement"] = dict(version=1, launches=torch.tensor(car.launches),
                                     memory=car.memory.state(), strategy=car.strategy.state())
        return state

    def practice(self, submit, reference, standard, generation, nexto):
        if self.learner is None:
            return []
        actor = self.learner.export()
        base = (1 << 120)+generation*16
        rng = Random(base)
        jobs = []
        step = self.learner.steps
        # All cars on our side make every decision themselves, even while
        # demonstration loss is fading. Rival policies are fixed for the game.
        def field(index, rival, *, scene=None):
            side, mode = rng.randrange(2), 1+(step+index)%3
            if scene is not None:
                source, start = scene
                mode, side = len(start.cars)//2, start.side
            else:
                source = "varied"
                if rival == "Nexto":
                    start = "kickoff" if step % 8 == 0 else rng.choice(STARTS[1:])
                elif index == 1 and step % 4 == 2:
                    start = "kickoff"
                else:
                    start = rng.choice((*STARTS, *BUILD, *FINISHES) if index == 1 else STARTS)
            weights = actor if rival == "self" else standard if rival == "standard" else None
            exercise = Exercise(start, source, rival, weights)
            jobs.append(submit(reference, actor, mode, side, exercise, base+index,
                               8 if rival == "Nexto" else 12, True))

        field(0, "self")
        field(1, "protected" if step % 2 else "standard")
        # LAN and retry already alternate by generation. Do not use the
        # same parity to pick between that source and the archive.
        scene = rng.choice(self.positions) if self.positions else None
        field(2, "standard" if step % 2 else "protected", scene=scene)
        if step >= FADE//2:
            field(3, "self")
        if step >= FADE:
            field(4, "standard" if step % 2 else "protected")
        # This call runs synchronously in the trainer process. Submit the
        # other fields first so they can run alongside native Nexto.
        if nexto and step % 4 == 0:
            field(5, "Nexto")
        return jobs

    def learn(self, assisted, jobs, lessons):
        r = self.report
        if self.learner is None:
            for game in assisted:
                self.examples.extend(game.get("bootstrap", ())[:PRIME-len(self.examples)])
            r["initialExamples"] = len(self.examples)
            if len(self.examples) == PRIME:
                self.learner = DirectLearner(self.device)
                r["prime"] = self.learner.prime(self.examples)
                r["ready"] = True
                self.examples.clear()
            return
        if not jobs:
            return
        games = [job.result() for job in jobs]
        stats = Counter()
        for game in games:
            stats.update(game["counts"])
        paths = [p for game in games for p in game["paths"] if p]
        if (sum(map(len, paths)) != stats["decisions"] or any(
                game["counts"]["games"] != int(game.get("complete", True)) for game in games)):
            raise ValueError("Incomplete autonomous batch")
        strength = max(0., 1.-self.learner.steps/FADE)
        rows = []
        if strength:
            from match_free_play import bootstrap
            # Only the command is a label. Strip the previous tactic and
            # teacher proposal from the observation, just as during warm-up.
            rows = [(bootstrap(x)[0], action, weight) for x, action, weight in lessons]
        memory = self.learner.memory
        if memory is not None:
            memory.collect(assisted, direct=False)
            memory.collect(games, direct=True)
            memory.collect(self.corrections, direct=False)
            memory.collect((g["mentor"] for g in games if "mentor" in g), direct=False)
            self.corrections.clear()
            retained = memory.lessons(self.learner.steps)
            if retained:
                rows.extend(retained)
                strength = max(strength, memory.strength)
        metrics = self.learner.update(paths, lessons=rows, imitation=strength)
        if memory is not None:
            self._progress(metrics)
        r.update(updates=self.learner.steps, optimizer=metrics, coachingWeight=strength)
        r["exampleUses"] += metrics["lessonSamples"]
        for key in METRICS:
            r["totals"][key] += int(stats[key])
        for game in games:
            if not game.get("complete", True):
                continue
            source = game["source"]
            r["sources"][source] = r["sources"].get(source, 0)+1
            r["rivals"][game["rival"]] += 1

    def challenger(self):
        if self.learner is not None and self.learner.steps:
            return self.learner.export()
        return None


def advantage(direct, assisted):
    """Use the match result first, with goal difference as the tiebreaker."""
    def score(r):
        return r["wins"]-r["losses"], r["goalsFor"]-r["goalsAgainst"]
    return (score(direct) > score(assisted)) - (score(direct) < score(assisted))
