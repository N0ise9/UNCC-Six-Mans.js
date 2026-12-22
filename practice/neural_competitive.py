"""Read-only tests of the main playing policy against full-strength Nexto."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep, time_ns

import psutil
import torch

from neural_competition import source
from neural_match_probe import benchmark
from neural_model import Agent, NeuralTeam, load_tensors, save_tensors
from policy import HOME, save_snapshot
from run import exclusive


SEED = 941783
INTERVAL = 1500
RESULTS = ("baseline", "candidate", "contest", "fresh", "history")


def _team(row):
    play = row["openPlay"]
    return dict(shots=row["shots"], touches=play["touches"], speed=play["meanSpeed"],
                emptyRate=play["emptyRate"], small=play["smallPickups"], large=play["largePickups"],
                **{k: play[k] for k in ("meanBoost", "closestShare", "closestDecisions", "highTouches",
                                        "highWindows", "wonHighWindows", "usefulHighWindows",
                                        "usefulHighTouches", "landings", "movingLandings")})


def _summary(row, generation):
    side = _team(row["candidate"])
    return dict(iteration=generation, **{k: side[k] for k in ("shots", "touches", "speed", "emptyRate", "small", "large")},
                **{k: row[k] for k in ("games", "wins", "draws", "losses", "goalsFor", "goalsAgainst")})


class Competitive:
    """Pin a single playing copy until every matched suite completes."""
    def __init__(self, home, stop):
        self.home, self.stop = home, stop
        self.root = home / "neural"
        self.path = self.root / "competitive.json"
        self.pending = self.root / "competitive-pending.pt"
        path = self.root / "competitive-base.pt"
        self.base = load_tensors(path)
        self.generation = self.base["generation"]
        self.identity = dict(baseGeneration=self.generation, baseDigest=sha256(path.read_bytes()).hexdigest(),
                             suite=1, seed=SEED, stablePickups=True)
        self.results = dict(baseline=None, candidate=None, contest=None, fresh=None, history=[])
        self.testing = None
        if self.path.exists():
            previous = json.loads(self.path.read_bytes())
            self.check_identity(previous)
            self.results = {key: previous[key] for key in RESULTS}

    def check_identity(self, record):
        if any(record.get(k) != v for k, v in self.identity.items()):
            raise ValueError("Competitive comparison and frozen control do not match")

    def publish(self, phase):
        save_snapshot(self.path, dict(**self.identity, **self.results, version=1, phase=phase, pid=os.getpid(),
                                     updated=time_ns()//1_000_000, testingGeneration=self.testing))

    def pin(self):
        previous = self.results["candidate"]
        due = previous["iteration"] + INTERVAL if previous else self.generation + 1
        if self.pending.is_file():
            pinned = load_tensors(self.pending)
            self.check_identity(pinned)
            if pinned["generation"] >= due:
                return pinned
            # A process may have exited just after publishing the complete suite.
            if not previous or previous["iteration"] != pinned["generation"]:
                raise ValueError("Out-of-order competitive checkpoint")
            self.pending.unlink(missing_ok=True)
        # Between suites poll only the main trainer's small heartbeat.
        status = self.root / "status.json"
        if status.is_file() and json.loads(status.read_bytes())["generation"] < due:
            return None
        training = load_tensors(self.root / "training.pt")
        if training["generation"] < due:
            return None
        pinned = dict(**self.identity, generation=training["generation"], completed={},
                      agent=training.get("playing", training["agent"]))
        save_tensors(self.pending, pinned)
        return pinned

    def run_next(self):
        if self.stop():
            raise InterruptedError
        pinned = self.pin()
        if pinned is None:
            return False
        generation = self.testing = pinned["generation"]
        completed = pinned["completed"]
        opponent = source(self.home)
        if opponent is None:
            raise RuntimeError("Verified Nexto installation unavailable")

        def measure(label, weights, seed):
            if self.stop():
                raise InterruptedError
            if label not in completed:
                self.publish("testing")
                agent = Agent().eval()
                agent.load_state_dict(weights)
                row, = benchmark(lambda: NeuralTeam(agent), nexto=opponent, sizes=(3,), pairs=4,
                                 seconds=45, clock=300, seed=seed, lan_kickoff=True,
                                 stop=self.stop, stable_pickups=True)
                # Save only whole groups in private progress. A pause during
                # the next group never exposes unmatched dashboard figures.
                completed[label] = row
                save_tensors(self.pending, pinned)
            return completed[label]

        fixed = self.results["baseline"]
        if fixed is None:
            fixed = _summary(measure("control", self.base["agent"], SEED), self.generation)
        row = measure("current", pinned["agent"], SEED)
        current = _summary(row, generation)
        contest = dict(iteration=generation, games=row["games"], norm=_team(row["candidate"]),
                       nexto=_team(row["opponent"]))
        seed = SEED + 1000000 + generation
        fresh = dict(seed=seed,
                     baseline=_summary(measure("freshControl", self.base["agent"], seed), self.generation),
                     candidate=_summary(measure("freshCurrent", pinned["agent"], seed), generation))
        if self.stop():
            raise InterruptedError
        self.results = dict(baseline=fixed, candidate=current, contest=contest, fresh=fresh,
                            history=self.results["history"][-63:] + [current])
        self.testing = None
        self.publish("ready")
        self.pending.unlink(missing_ok=True)
        return True


def start(home, parent):
    """Launch only when the main trainer has provided a frozen reference."""
    if not (home / "neural" / "competitive-base.pt").is_file() or not source(home):
        return None
    try:
        return subprocess.Popen(
            [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--parent", str(parent),
             "--home", str(home)],
            env=os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as error:
        print(f"Competitive comparison unavailable ({type(error).__name__}).", flush=True)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=int, required=True)
    parser.add_argument("--home", type=Path, default=HOME)
    args = parser.parse_args()
    if args.parent < 1:
        parser.error("Expected a positive trainer process ID")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if psutil.WINDOWS else 10)
    next_poll, cancelled = 0., False

    def stop():
        nonlocal next_poll, cancelled
        if not cancelled and monotonic() >= next_poll:
            next_poll = monotonic() + .2
            cancelled = (not psutil.pid_exists(args.parent) or (args.home / "training.paused").exists()
                         or (args.home / "replays.stop").exists()
                         or (args.home / "sparring" / "nexto" / "disabled").exists())
        return cancelled

    with exclusive("neural-competitive"):
        if stop():
            return
        tester = Competitive(args.home, stop)
        while not stop():
            delay = 5
            try:
                if not tester.run_next():
                    tester.publish("ready")
            except InterruptedError:
                break
            except Exception as error:
                tester.publish("error")
                print(f"Competitive comparison deferred ({type(error).__name__}).", flush=True)
                delay = 60
            for _ in range(5 * delay):
                if stop():
                    break
                sleep(.2)
        tester.publish("paused")


if __name__ == "__main__":
    main()
