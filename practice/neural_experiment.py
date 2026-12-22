"""Run a separate, resumable navigation learner beside the normal trainer."""
import argparse
from collections import Counter
import json
import os
from random import Random
from time import monotonic, time_ns

import psutil
import torch

import neural_competition
import neural_health
import neural_ladder
import neural_league
import neural_sequences
import neural_transfer
from neural_data import ReplayData
from neural_match_lessons import MatchLessons
from neural_match_probe import benchmark
from neural_model import NeuralTeam, load_tensors, save_tensors
from neural_navigation import NavigationAgent
from neural_play import frozen_teacher
from neural_ppo import learn
from neural_rollouts import Fields
from neural_train import historical
from policy import HOME, save_snapshot
from run import exclusive
from scenes import load_scenes


SEED = 941783
TRACE = .986
INTERVAL = 250
FOLDER = "routes-v1"


def directory(home):
    return home / "neural" / "experiments" / FOLDER


def summary(row, iteration):
    team = row["candidate"]
    play = team["openPlay"]
    return dict(iteration=iteration, shots=team["shots"], touches=play["touches"],
                speed=play["meanSpeed"], emptyRate=play["emptyRate"],
                small=play["smallPickups"], large=play["largePickups"],
                **{k: row[k] for k in ("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst")})


def source(home):
    """Freeze the playing policy exactly once. Never update the parent checkpoint."""
    path = directory(home) / "baseline.pt"
    if not path.exists():
        record = load_tensors(home / "neural" / "training.pt")
        save_tensors(path, dict(agent=record.get("playing", record["agent"]), generation=record["generation"]))
    return load_tensors(path)


class Experiment:
    def __init__(self, home, stop):
        self.home = home
        self.root = directory(home)
        self.stop = stop
        self.opponent = neural_competition.source(home)
        if not self.opponent:
            raise RuntimeError("The full-strength test requires the verified local Nexto installation")
        self.base = source(home)
        self.generation = self.base["generation"]
        self.agent = NavigationAgent.from_baseline(self.base["agent"]).eval()
        # Fine tune the inherited controller conservatively. Give the new
        # route head a separate rate and its own Adam moments.
        old = [p for name, p in self.agent.named_parameters() if not name.startswith("navigation.")]
        self.optimizer = torch.optim.Adam([dict(params=old, lr=1.e-5),
                                            dict(params=self.agent.navigation.parameters(), lr=6.e-4)], eps=1.e-5)
        self.counts = Counter()
        self.rng = Random(self.generation)
        self.control = self.result = self.fresh = None
        self.history = []
        self.checkpoint = self.root / "experiment.pt"
        if self.checkpoint.exists():
            state = load_tensors(self.checkpoint)
            if state.get("experiment") != FOLDER or state["generation"] != self.generation:
                raise ValueError("Experiment and frozen control do not match")
            self.agent.load_state_dict(state["agent"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.counts.update(state["counts"])
            self.rng.setstate(state["random"])
            torch.set_rng_state(state["torchRandom"])
            self.result = state["result"]
            self.fresh = state.get("fresh")
            self.history = state.get("history", [])
            if self.result and not self.history:
                self.history.append(dict(candidate=self.result))
        neural_health.validate(self.agent, self.optimizer)
        self.control_path = self.root / "baseline.json"
        if self.control_path.exists():
            prior = json.loads(self.control_path.read_bytes())
            if prior["generation"] != self.generation or prior["seed"] != SEED:
                raise ValueError("Unexpected benchmark control")
            self.control = summary(prior["result"], 0)
        self.publish("warming")
        self.fields = Fields([1, 2, 3] * 2, ["situations"] * 3 + ["matches"] * 3)
        self.lessons = MatchLessons(gameplay=True, finishing=True, routes=True)
        self.data = ReplayData(home / "neural-replays.json")
        self.context = self.scenes = None

    def publish(self, phase):
        c = self.counts
        refuel = {key: c["refuel_" + key] for key in ("attempts", "verified", "big", "used")}
        levels = [neural_ladder.Ladder(size, counts=c).level for size in (1, 2, 3)]
        save_snapshot(self.root / "status.json", dict(
            version=1, phase=phase, pid=os.getpid(), updated=time_ns()//1_000_000,
            baseGeneration=self.generation, decisions=c["steps"], updates=c["iterations"],
            refuel=refuel, levels=levels, candidate=self.result, baseline=self.control, fresh=self.fresh,
            ladder=neural_ladder.report(c, True), routes={k: c["route_"+k] for k in ("small", "big")}))

    def save(self):
        save_tensors(self.checkpoint, dict(experiment=FOLDER, generation=self.generation,
                     agent=self.agent.state_dict(), optimizer=self.optimizer.state_dict(),
                     counts=dict(self.counts), random=self.rng.getstate(), torchRandom=torch.get_rng_state(),
                     result=self.result, fresh=self.fresh, history=self.history))

    def check(self):
        if self.stop():
            raise InterruptedError

    def test(self):
        """Report only. Never feed test starts or outcomes to the optimizer or ladder."""
        with torch.random.fork_rng(devices=[]):
            row, fresh = self.compare()
        self.check()
        n = self.counts["iterations"]
        self.result, self.fresh = summary(row, n), fresh
        self.history = self.history[-63:] + [dict(candidate=self.result, fresh=fresh)]
        self.save()
        save_snapshot(self.root / "comparison.json", dict(seed=SEED, baseGeneration=self.generation,
                      iteration=n, result=row, history=self.history))
        self.publish("learning")

    def compare(self):
        self.publish("testing")
        options = dict(nexto=self.opponent, sizes=(3,), pairs=4, seconds=45, seed=SEED,
                       clock=300, lan_kickoff=True, stop=self.stop)
        if self.control is None:
            row = benchmark(self.base["agent"], **options)[0]
            save_snapshot(self.control_path, dict(generation=self.generation, seed=SEED, result=row))
            self.control = summary(row, 0)
            self.publish("testing")
        n = self.counts["iterations"]
        row = benchmark(lambda: NeuralTeam(self.agent), **options)[0]
        fresh = None
        if n >= 70:
            # New matched starts each time. Compare both with the frozen
            # controller and with exactly the initial route preferences.
            fresh = dict(seed=SEED + 1000000 + n)
            options["seed"] = fresh["seed"]
            initial = NavigationAgent.from_baseline(self.base["agent"]).eval()
            for name, actor in (("baseline", self.base["agent"]), ("initial", lambda: NeuralTeam(initial)),
                                ("candidate", lambda: NeuralTeam(self.agent))):
                self.check()
                self.publish("testing")
                trial = benchmark(actor, **options)[0]
                fresh[name] = summary(trial, n if name == "candidate" else 0)
        return row, fresh

    def train(self):
        c = self.counts
        if self.context is None or c["iterations"] % 50 == 0:
            labels, pool = historical(self.home / "neural", self.rng)
            self.context = frozen_teacher() | {"league": labels}, pool
            self.scenes = load_scenes(self.home / "replay-scenes.json")
            self.data.refresh()
        levels = neural_league.levels(c) | neural_sequences.levels(c)
        levels.update(gameplay=True, retention=True, finishing=True, routes=True,
                      match_focus=True, match_review=True, transfer=neural_transfer.plan(c),
                      match_temperature=.72, trace_decay=TRACE, sparring=self.opponent,
                      ladder={k: v for k, v in c.items() if k.startswith("ladder_")})
        refresh = c["iterations"] % 50 == 0 or not self.fields.arenas[0].learners
        rollout, stats = self.fields.run(self.agent, 128, levels,
                                         self.context if refresh else None, self.scenes, self.check)
        paths, pursuits, cover, finishes = self.fields.take_lessons()
        self.lessons.paths.extend(paths)
        self.lessons.pursuit.paths.extend(pursuits)
        self.lessons.cover.paths.extend(cover)
        self.lessons.finishing.extend(finishes)
        stats["attack_verified"] += len(finishes)
        # New examples are admitted only after an active pickup, safe return
        # to support and failure of the coasting alternative on the same start.
        for _ in range(4):
            self.lessons.refuel.practice(self.agent, self.rng, stats, self.check)
        self.check()
        updates, _ = learn(self.agent, self.optimizer, rollout, self.data, self.rng,
                           self.generation + c["iterations"], "cpu", lambda: None,
                           lessons=self.lessons, actor=self.agent, gameplay=True,
                           replay_metrics=stats, trace_decay=TRACE)
        neural_health.validate(self.agent, self.optimizer)
        neural_league.adapt(c, stats)
        neural_sequences.adapt(c, stats)
        c.update(stats)
        c.update(iterations=1, steps=len(rollout.actions), optimizer_steps=updates)
        self.save()
        self.publish("learning")

    def run(self, iterations=None):
        start = self.counts["iterations"]
        try:
            while True:
                self.check()
                n = self.counts["iterations"]
                tested = self.result and self.result["iteration"] == n
                if (n == 12 or n >= 70 and not self.fresh or n > 0 and n % INTERVAL == 0) and not tested:
                    self.test()
                if iterations is not None and n - start >= iterations:
                    break
                self.train()
        except InterruptedError:
            pass
        except Exception:
            self.publish("error")
            raise
        finally:
            self.data.close()
        self.publish("paused")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--parent", type=int, help="Follow an active trainer until it stops")
    mode.add_argument("--iterations", type=int, help="Run a bounded local comparison")
    args = parser.parse_args()
    if (args.iterations is not None and args.iterations < 1) or (args.parent is not None and args.parent < 1):
        parser.error("Use a positive iteration count or trainer process ID")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if psutil.WINDOWS:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    last = -1.

    def stopped():
        nonlocal last
        if monotonic() - last < .20:
            return False
        last = monotonic()
        return ((HOME / "training.paused").exists() or (HOME / "replays.stop").exists()
                or args.parent is not None and (not psutil.pid_exists(args.parent) or
                                                not (directory(HOME) / "enabled").is_file()))

    with exclusive("neural-routes"):
        if not stopped():
            Experiment(HOME, stopped).run(args.iterations)


if __name__ == "__main__":
    main()
