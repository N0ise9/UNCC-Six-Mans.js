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
        from match_autonomy import Autonomy
        self.autonomy = Autonomy(next(model.parameters()).device, self.report, report["generation"],
                                 state and state.get("autonomous"))
        from match_promotion import Promotion
        self.promotion = Promotion(self.autonomy.report, state and state.get("promotion"))

    def state(self):
        return dict(generation=self.report["foundationGeneration"], foundation=self.foundation,
                    learner=self.learner.state(), nextoTests=list(self.matches), autonomous=self.autonomy.state(),
                    promotion=self.promotion.state())

    def practice(self, submit, generation, *, home=None, standard=None, examples=(), nexto=False):
        # The first two fields preserve the original rotation of fresh situations.
        # Seeds here never overlap a rehearsal, approval or matched test.
        from match_exchange import Exercise
        from match_lan_experience import recent, from_replay
        weights = self.learner.export()
        base = (1 << 112)+8*generation
        rng = Random(base)
        games = []
        self.autonomy.positions.clear()

        def field(mode, side, opening, source, rival, seconds):
            start = (opening if standard is None else
                     Exercise(opening, source, rival, standard if rival == "standard" else None,
                              bootstrap=self.autonomy.learner is None))
            if source != "varied":
                self.autonomy.positions.append((source, opening))
            games.append(submit(self.reference, weights, mode, side, start,
                                base+len(games), seconds, True))

        for i in range(2):
            mode = 1+(generation+i) % 3
            pool = STARTS if i == 0 else (*STARTS, *BUILD, *FINISHES)
            opening = "kickoff" if i == 0 and generation % 4 == 2 else rng.choice(pool)
            field(mode, rng.randrange(2), opening, "varied",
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
            opening = "kickoff" if generation % 4 == 0 else rng.choice(STARTS[1:])
            field(mode, rng.randrange(2), opening, "varied", "Nexto", 8)
        return games

    def learn(self, futures, autonomous=()):
        from match_coach import encode
        games = [work.result() for work in futures]
        paths = [path for game in games for path in game["paths"] if path]
        stats = _sum(games, TOTALS)
        exchange = self.report["exchange"]
        discoveries = []
        for game in games:
            if "source" not in game or game["source"] == "regulation":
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
        self.autonomy.learn(games, autonomous, batch)
        # The selector can learn verified tactics. Exploratory control
        # samples belong only to this learner's on-policy update.
        return rng.sample(discoveries, min(8, len(discoveries)))

    def _actors(self):
        actors = dict(candidate=self.learner.export(), reference=None)
        direct = self.autonomy.challenger()
        if direct is not None:
            actors["direct"] = direct
        return actors

    def install_incumbent(self, generation):
        if self.promotion.incumbent is None:
            driver = self.autonomy.learner if self.autonomy.report["selected"] else self.learner
            self.promotion.install(generation, driver.steps, driver.export())

    def challenge(self, generation, nexto):
        if self.promotion.challenger is None:
            direct = self.autonomy.report["promotion"]["nominee"]
            driver = self.autonomy.learner if direct else self.learner
            self.promotion.nominate(generation, driver.steps, driver.export(), nexto)

    def published(self):
        if self.promotion.incumbent is not None:
            return self.promotion.incumbent
        if self.autonomy.report["selected"]:
            return self.autonomy.learner.export()
        return self.learner.export()

    def compare(self, submit, generation):
        # A matched pair on both colors, in every mode. Neither controller
        # nor opponent gets to update until the complete set finishes.
        actors = self._actors()
        work = {name: [] for name in actors}
        rng = Random((1 << 110)+generation)
        for mode in (1, 2, 3):
            start = rng.choice(STARTS)
            seed = (1 << 110)+4*generation+mode
            for side in (0, 1):
                for name, actor in actors.items():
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
        actors = self._actors()
        seconds = 8
        row = dict(mode=mode, generation=generation)
        for name, actor in actors.items():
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
        # Only compare results from starts played by every displayed driver.
        paired = [r for r in self.matches if actors.keys() <= r.keys()]
        totals = {name: {k: sum(r[name][k] for r in paired) for k in TEST} for name in actors}
        self.report["nexto"] = dict(generation=generation, seconds=seconds,
                                    modes=sorted({r["mode"] for r in paired}), **totals)

    def compare_kickoffs(self, home, generation):
        """Separate from open play. All drivers face the same six fresh starts."""
        from match_free_play import play
        from match_openings import METRICS
        base = (1 << 126)+4*generation
        check = dict(generation=generation)
        for name, actor in self._actors().items():
            totals = Counter()
            for mode in (1, 2, 3):
                for side in (0, 1):
                    game = play(home, self.reference, actor, mode, side, "kickoff", base+mode,
                                6, False, kickoff_test=True)
                    if game["paths"] or game.get("kickoffs", {}).get("games") != 1:
                        raise ValueError("Incomplete Nexto kickoff test")
                    totals.update(game["kickoffs"])
            check[name] = {k: int(totals[k]) for k in METRICS}
        self.report["kickoffs"] = check

    def select_driver(self, submit, generation):
        """Short comparisons nominate the next frozen challenger during regulation training."""
        from match_autonomy import advantage
        trial = self.report["benchmark"]
        if trial["generation"] != generation or "direct" not in trial:
            return
        r = self.autonomy.report
        score = {k: Counter(trial[k]) for k in ("candidate", "direct")}
        if self.matches and self.matches[-1]["generation"] == generation:
            for k in score:
                score[k].update(self.matches[-1][k])
        memory = getattr(self.autonomy.learner, "memory", None)
        if memory is not None:
            memory.assess(generation, score["direct"], score["candidate"])
            self.autonomy._progress({})
            check = self.autonomy.learner.button_check()
            if check:
                r["buttons"] = dict(generation=generation, **check)
        screen = advantage(score["direct"], score["candidate"])
        result = dict(generation=generation, screen=screen, starts=score["direct"]["games"])
        r["selection"] = result
        nominated = r.get("promotion", {}).get("nominee", r["selected"])
        if not screen or (screen > 0) == nominated:
            return

        # Recheck the same two frozen policies on twelve new starts. Six
        # different seeds, both colors, no lessons or parameter updates here.
        actors = {"candidate": self.learner.export(), "direct": self.autonomy.challenger()}
        jobs = {name: [] for name in actors}
        base = (1 << 122)+generation*8
        rng = Random(base)
        for i in range(6):
            start = rng.choice(STARTS)
            for side in (0, 1):
                for name, actor in actors.items():
                    jobs[name].append(submit(self.reference, actor, 1+i%3, side,
                                             start, base+i, SECONDS, False))
        confirmation = {name: _sum([j.result() for j in work], TEST) for name, work in jobs.items()}
        if any(row["games"] != 12 or row["wins"]+row["draws"]+row["losses"] != 12
               for row in confirmation.values()):
            raise ValueError("Incomplete learner comparison")
        result["confirmation"] = advantage(confirmation["direct"], confirmation["candidate"])
        if result["confirmation"] != screen:
            return
        # A pair on one spawn isn't enough to veto an otherwise better
        # player. Only block a switch for a clear breakdown across modes.
        check = self.report.get("kickoffs")
        if check and check["generation"] == generation and "direct" in check:
            challenger, incumbent = ((check["direct"], check["candidate"]) if screen > 0
                                     else (check["candidate"], check["direct"]))
            if (challenger["losses"] >= incumbent["losses"]+4
                    and challenger["unanswered"] >= incumbent["unanswered"]+4):
                result["kickoffRegression"] = True
                return
        if "promotion" in r:
            r["promotion"]["nominee"] = screen > 0
        else:
            r.update(selected=screen > 0, switchedAt=generation)
