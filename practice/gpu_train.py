"""Train an isolated copy of Norm's autonomous motor policy on GPU self-play.

The default benchmark never writes a checkpoint. With --run, only the
experiment's parent, latest optimizer/model and summary are saved.
"""
import argparse
import json
import os
from pathlib import Path
import re
from time import perf_counter

import torch

from gpu_actor import Actor
from gpu_fields import Fields
from gpu_match import TRAINING_EVENTS, HZ, Matches, Transition
from gpu_moves import freeze
from policy import HOME


class Rollout:
    """Replay a single CUDA graph into a bounded PPO buffer on one stream."""
    def __init__(self, game, window):
        self.game = game
        self.window = window
        # Initialize the CUDA libraries and constant tensors before capture.
        for _ in range(3):
            game.step()
        self.graph = torch.cuda.CUDAGraph()
        self.stream = torch.cuda.current_stream()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.row = game.step()
        self.batch = Transition(*(v.new_empty((window, *v.shape)) for v in self.row))

    def collect(self):
        for t in range(self.window):
            self.graph.replay()
            for buf, src in zip(self.batch, self.row):
                buf[t].copy_(src)
        self.stream.synchronize()

    def train(self):
        start = perf_counter()
        self.collect()
        split = perf_counter()
        b = self.batch
        metrics = self.game.actor.update(*b[:6], self.game.training_rows(self.game.x),
                                         policy_mask=b.policy_mask)
        learners = metrics.pop("decisions")
        fields = self.game.f.n * self.window
        metrics.update(decisions=fields*self.game.f.c, learnerDecisions=learners,
                       movementDecisions=learners-metrics["rawDecisions"])
        counts = dict(zip(TRAINING_EVENTS, (int(n) for n in b.events.sum(0).tolist()), strict=True))
        self.stream.synchronize()
        elapsed = perf_counter() - start
        return dict(metrics, **counts, seconds=elapsed, rolloutSeconds=split-start,
                    fieldSecondsPerSecond=fields / HZ / elapsed,
                    carDecisionsPerSecond=metrics["decisions"] / elapsed)


def save(path, data):
    tmp = path.with_suffix(".partial")
    if path.suffix == ".pt":
        torch.save(data, tmp)
    else:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def run(args):
    rows = args.fields * 2 * args.team_size * args.window
    if (not 1 <= args.fields <= 4096 or not 8 <= args.window <= 1024 or
            rows > Actor.max_rows or args.updates < 1 or not 0 <= args.seed < 2**32):
        raise ValueError("Use 1–4096 fields, 8–1024 decisions, at most 524288 rows per update "
                         "and a nonnegative 32-bit seed")
    if args.resume and (not args.run or args.parent):
        raise ValueError("Use --resume with --run NAME and its own frozen parent")
    folder = None
    if args.run is not None:
        if not re.fullmatch("[A-Za-z0-9_-]{1,64}", args.run):
            raise ValueError("Use a short run name with letters, digits, underscores or hyphens")
        folder = HOME / "gpu-selfplay" / args.run
        if folder.is_symlink() or folder.resolve().parent != (HOME / "gpu-selfplay").resolve():
            raise ValueError("Invalid run directory")
        if not args.resume and folder.exists():
            raise FileExistsError("Use a new experiment name or resume this run")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    torch.set_num_threads(1)
    device = torch.device("cuda", torch.cuda.current_device())
    free, _ = torch.cuda.mem_get_info(device)
    # Reserve space for native physics, history, network activations and other apps.
    if free < 2**31 + rows * 6500 + args.fields * args.team_size * 1000000:
        raise MemoryError("Insufficient GPU headroom. Reduce --fields or --window")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        base = 0
        totals = dict.fromkeys((*TRAINING_EVENTS, "decisions", "learnerDecisions",
                                "movementDecisions", "rawDecisions", "seconds"), 0)
        if args.resume:
            if not (folder / "parent.pt").is_file():
                raise ValueError("Missing frozen parent")
            data = torch.load(folder / "candidate.pt", map_location="cpu", weights_only=True)
            actor = Actor(data["generation"], device, data)
            parent = torch.load(folder / "parent.pt", map_location="cpu", weights_only=True)
            if parent["generation"] != actor.generation:
                raise ValueError("Candidate and frozen parent do not match")
            base = data["gpuUpdates"]
            totals.update({key: value for key, value in data["totals"].items() if key in totals})
            # Early league trials recorded first-contact intervals under
            # names that could be confused with the settled kickoff result.
            for rival_name in ("vsNexto", "vsParent"):
                for old, new in (("Won", "FirstContactFor"), ("Lost", "FirstContactAgainst"),
                                 ("Tied", "SameInterval")):
                    totals[rival_name+new] += data["totals"].get(rival_name+"Kickoffs"+old, 0)
            if "learnerDecisions" not in data["totals"]:
                totals["learnerDecisions"] = totals["rawDecisions"] = totals["decisions"]
        else:
            if args.parent:
                parent = torch.load(args.parent, map_location="cpu", weights_only=True)
                actor = Actor(parent["generation"], device, None)
                actor.model.load_state_dict(parent["model"])
            else:
                actor = Actor.from_checkpoint(HOME, device)
                parent = dict(generation=actor.generation, model=actor.model.state_dict(),
                              moves=freeze(actor.movement), foundation=actor.foundation)
                if actor.movement:
                    parent["lessons"] = {key: actor.movement["memory"][key]
                                         for key in ("states", "actions")}
            # Start fresh Adam moments for the different observation and
            # reward distributions. Resumes keep this run's own moments.
            actor.optimizer.state.clear()
            actor.driver.steps = 0
        actor.anchor(parent["model"])
        actor.rehearse(parent.get("lessons"))
        moves = parent.get("moves")
        rival = getattr(args, "rival", None) or (data.get("rival", "self") if args.resume else "mixed")
        if args.resume and rival != data.get("rival", "self"):
            raise ValueError("Resumes must keep the recorded opponent mix")
        seed = args.seed + base
        torch.manual_seed(seed)
        details = dict(device=torch.cuda.get_device_name(device), parent=actor.generation,
                       fields=args.fields, teamSize=args.team_size, window=args.window,
                       seed=seed, run=args.run, rival=rival, movements=moves is not None,
                       initialRetention=actor.retention_metrics())
        print(json.dumps(details), flush=True)
        with Fields(args.fields, args.team_size, seed) as f:
            actor.schedule_exploration(base)
            game = Matches(f, actor, seed, moves=moves, rival=rival)
            trial = Rollout(game, args.window)
            if folder and not args.resume:
                folder.mkdir(parents=True)
                save(folder / "parent.pt", dict(generation=actor.generation, model=actor.model.state_dict(),
                                                moves=moves, foundation=parent.get("foundation"),
                                                lessons=parent.get("lessons")))
            for update in range(base + 1, base + args.updates + 1):
                actor.schedule_exploration(update-1)
                result = dict(update=update, **trial.train())
                for key in totals:
                    totals[key] += result[key]
                print(json.dumps(result, allow_nan=False), flush=True)
                if folder:
                    checkpoint = dict(actor.driver.state(), generation=actor.generation,
                                      gpuUpdates=update, totals=totals, moves=moves, rival=rival,
                                      foundation=parent.get("foundation"))
                    save(folder / "candidate.pt", checkpoint)
                    save(folder / "status.json", dict(details, **result, totals=totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=int, default=128)
    parser.add_argument("--team-size", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=4491)
    parser.add_argument("--rival", choices=("mixed", "self", "parent", "league", "nexto"),
                        help="Mixed splits self-play and frozen-parent opponents. League replaces "
                             "half the parent fields with the locally installed Nexto opponent.")
    parser.add_argument("--parent", type=Path, help="Start from a frozen GPU parent instead of the live driver")
    parser.add_argument("--run", help="Save a separate candidate in the practice data directory")
    parser.add_argument("--resume", action="store_true", help="Resume candidate weights with fresh matches")
    run(parser.parse_args())
