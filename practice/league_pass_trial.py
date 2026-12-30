"""Compare pass budgets from a paused league. Only writes to a new scratch directory."""
import argparse
import gc
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from league_train import Training
import torch
from competitive_checks import freeze
from gpu_league import League
from league_modes import next_mode
from policy import HOME


def trial(home, scratch, checkpoint, name, seed, waves):
    torch.manual_seed(seed)
    t = Training(home)
    t.resume("cuda", checkpoint["academy"])
    v, model = t.report, t.model
    if v["updates"] != checkpoint["updates"] or v["championUpdate"] != checkpoint["championUpdate"]:
        raise RuntimeError("The checkpoint changed during the comparison")
    adaptive = name == "adaptive"
    passes, divisor = (4, 3) if adaptive else (int(name), int(name))
    if not (scratch/"before.pt").exists():
        t.export(scratch/"before.pt", freeze(model, v["updates"]))
        t.export(scratch/"champion.pt", t.champion)
    league = League(model, t.champion, t.opponent, model.optimizer.state_dict(),
                    fields=v["fields"], window=v["window"], seed=seed,
                    jump_practice=t.jumps, play_memory=t.play_memory, passes=passes, reduce_noise=True)
    try:
        league.actor.adaptive_passes = adaptive
        league.exploration = v["exploration"]
        league.actor.anchor_weight = v["anchorWeight"]
        league.steering_since = v["steeringSince"]
        league.mixes = t.schedule.targets()
        for group in league.actor.optimizer.param_groups:
            group["lr"] = v["learningRate"]/divisor
        for group in model.strategy.optimizer.param_groups:
            group["lr"] *= 2/divisor
        print("start", name, v["updates"], v["championUpdate"], v["learningRate"], seed, flush=True)
        durations, changes, clips, counts = [], [], [], Counter()
        games, transfer = Counter(), Counter()
        with (scratch/f"{name}.jsonl").open("x") as log:
            for i in range(1, waves+1):
                if not (t.root/"paused").exists():
                    raise RuntimeError("Trainer resumed during trial")
                # Extra symmetry samples on later passes must not change the
                # next rollout's random draws. Actions still depend on policy.
                torch.manual_seed(seed+i)
                mode = next_mode(v)
                row = league.train(model, mode, v["updates"])
                if not row["profileReady"] or not 0 <= row["epochs"] <= passes:
                    raise RuntimeError("Bad trial configuration")
                v["waves"] += 1
                v["updates"] += row["updates"]
                counts[row["epochs"]] += 1
                changes.append(row["kl"])
                clips.append(row["clipPct"])
                transfer.update(row["transfer"])
                games.update({k: g["games"] for k, g in row["opponents"].items()})
                if i > 4:
                    durations.append(row["seconds"])
                if i % 4 == 0:
                    b = league.graphs[mode].batch
                    torch.testing.assert_close(b.reward, b.credits.sum(-1))
                    snap = f"{name}-{i}"
                    t.export(scratch/(snap+".pt"), freeze(model, v["updates"]))
                    summary = dict(name=snap, update=v["updates"], waves=i, seconds=round(sum(durations),3),
                                   hist=dict(counts), meanKL=round(mean(changes),6), maxKL=round(max(changes),6),
                                   clip=round(mean(clips),2), games=dict(games), transfer=dict(transfer))
                    print(json.dumps(summary, allow_nan=False), file=log, flush=True)
                    if i % 20 == 0 or i == waves:
                        print(snap, summary["seconds"], dict(counts), summary["meanKL"], dict(games), flush=True)
    finally:
        league.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", nargs="+", choices=["2","3","4","adaptive"], default=["2","adaptive","4","3"])
    p.add_argument("--waves", type=int, default=80)
    a = p.parse_args()
    if a.waves%4 or not 8 <= a.waves <= 200 or len(a.arms) != len(set(a.arms)):
        p.error("Use unique arms and 8 to 200 waves in cycles of four")
    checkpoint = json.loads((HOME/"competitive/status.json").read_bytes())
    if checkpoint["phase"] != "paused" or not (HOME/"competitive/paused").exists():
        p.error("Pause league training first")
    torch.set_num_threads(1)
    a.scratch.mkdir()
    for arm in a.arms:
        trial(HOME, a.scratch, checkpoint, arm, a.seed, a.waves)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
