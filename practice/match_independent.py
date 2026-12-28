"""Independent action experiments with a protected, fixed reference controller."""
from collections import Counter, deque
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
        self.report.setdefault("exchange", dict.fromkeys((
            "variedGames", "replayGames", "lanGames", "retryGames", "standardGames", "NextoGames",
            "standardExamples", "NextoExamples", "lessonUses", "returnedTactics"), 0))
        # Keep raw situations and example banks in memory only.
        self.lessons = {name: deque(maxlen=192) for name in ("Nexto", "standard")}
        self.mistakes = deque(maxlen=12)
        self.reference = export(self.foundation)
        from match_live import _validate
        _validate(self.reference)
        for w in self.reference:
            w.flags.writeable = False
        self.learner = Learner(next(model.parameters()).device, state and state["learner"])
        self.matches = deque(state.get("nextoTests", ()) if state else (), maxlen=9)

    def state(self):
        return dict(generation=self.report["foundationGeneration"], foundation=self.foundation,
                    learner=self.learner.state(), nextoTests=list(self.matches))

    def practice(self, submit, generation, *, home=None, standard=None, examples=(), nexto=False):
        # The first two fields preserve the original rotation of fresh situations.
        # Seeds here never overlap a rehearsal, approval or matched test.
        from match_exchange import Exercise
        from match_lan_experience import recent, from_replay
        weights = self.learner.export()
        base = (1 << 112)+8*generation
        rng = Random(base)
        games = []

        def field(mode, side, opening, source, rival, seconds):
            start = (opening if standard is None else
                     Exercise(opening, source, rival, standard if rival == "standard" else None))
            games.append(submit(self.reference, weights, mode, side, start,
                                base+len(games), seconds, True))

        for i in range(2):
            mode = 1+(generation+i) % 3
            pool = STARTS if i == 0 else (*STARTS, *BUILD, *FINISHES)
            field(mode, rng.randrange(2), rng.choice(pool), "varied",
                  "standard" if i else "protected", SECONDS)
        if standard is None:
            return games

        # Replays contain positions and outcomes, not reliable button edges.
        # Restore only a physically supported state. Both sides act anew.
        scene = None
        source = "replay"
        seen = set()
        for f, _, weight, *_ in sorted(examples, key=lambda row: -rng.random()**(1./max(.01, row[2]))):
            if f.ball in seen:
                continue
            seen.add(f.ball)
            scene = from_replay(f)
            if scene:
                break
        if scene:
            field(len(scene.cars)//2, scene.side, scene, source, "standard", 8)

        # Alternate between a real LAN position and a failed simulation.
        # A replayed mistake cannot add itself back to the queue.
        lan = generation % 2 == 0 or not self.mistakes
        scene = None
        if lan and home is not None:
            for i in range(3):
                scene = recent(home, 1+(generation+i)%3, base+i)
                if scene:
                    break
        if scene:
            field(len(scene.cars)//2, scene.side, scene, "lan", "protected", 8)
        elif self.mistakes:
            scene = self.mistakes.popleft()
            field(len(scene.cars)//2, scene.side, scene, "retry", "protected", 8)

        # Native Nexto stays in the parent so workers never import Torch.
        if nexto and generation % 2 == 0:
            mode = 1+(generation//2) % 3
            field(mode, rng.randrange(2), rng.choice(STARTS), "varied", "Nexto", 8)
        return games

    def learn(self, futures):
        from match_coach import encode
        games = [work.result() for work in futures]
        paths = [path for game in games for path in game["paths"] if path]
        stats = _sum(games, TOTALS)
        exchange = self.report["exchange"]
        discoveries = []
        for game in games:
            if "source" not in game:
                continue
            exchange[game["source"]+"Games"] += 1
            if game["source"] != "retry":
                self.mistakes.extend(game["mistakes"])
            if game["rival"] in self.lessons:
                name = game["rival"]
                self.lessons[name].extend(game["lessons"])
                exchange[name+"Games"] += 1
                exchange[name+"Examples"] += len(game["lessons"])
            for example in game["discoveries"]:
                row = encode(example, None)
                if row is not None:
                    discoveries.append(row)
        rng = Random((1 << 100)+self.learner.steps)
        batch = []
        for name, bank in self.lessons.items():
            # Weight full-speed competitive examples more than familiar
            # examples, without allowing either to crowd out on-policy PPO.
            n = min(len(bank)//3, 32 if name == "Nexto" else 16)
            batch.extend(rng.sample(list(bank), n))
        metrics = self.learner.update(paths, lessons=batch)
        if metrics["decisions"] != stats["decisions"] or metrics["lessonSamples"] != len(batch):
            raise ValueError("Unmatched raw control samples")
        self.report.update(updates=self.learner.steps, optimizer=metrics)
        for k in TOTALS:
            self.report["totals"][k] += stats[k]
        exchange["lessonUses"] += len(batch)
        # The selector can learn verified tactics. Exploratory control
        # samples belong only to this learner's on-policy update.
        return rng.sample(discoveries, min(8, len(discoveries)))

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
        buttons = _sum([w.result() for w in work["candidate"]],
                       ("decisions", "jumpChanges", "boostChanges", "handbrakeChanges"))
        self.report["benchmark"] = dict(generation=generation, seconds=SECONDS, buttons=buttons, **rows)

    def compare_nexto(self, home, generation):
        """Compare on both colors against native Nexto. Never train on these games."""
        from match_attack_probe import Case, OPEN
        from match_learner_probe import play
        previous = self.matches[-1]["mode"] if self.matches else 0
        mode = previous % 3 + 1
        seed = (1 << 118)+generation
        start = Random(seed).choice(OPEN)
        weights = self.learner.export()
        seconds = 8
        row = dict(mode=mode, generation=generation)
        for name, actor in (("reference", None), ("candidate", weights)):
            scores = Counter()
            for side in (0, 1):
                case = Case(mode, side, seed, start, seconds)
                own, _ = play(case, self.reference, actor, home=home)
                scores.update(own)
            if scores["windows"] != 2 or sum(scores[k] for k in ("wins", "draws", "losses")) != 2:
                raise ValueError("Incomplete Nexto comparison")
            scores["games"] = 2
            row[name] = {k: int(scores[k]) for k in TEST}
        self.matches.append(row)
        totals = {name: {k: sum(r[name][k] for r in self.matches) for k in TEST}
                  for name in ("candidate", "reference")}
        self.report["nexto"] = dict(generation=generation, seconds=seconds,
                                    modes=sorted({r["mode"] for r in self.matches}), **totals)
