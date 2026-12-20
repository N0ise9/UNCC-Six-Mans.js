"""Private CPU A/B for uncued saves. Never writes to the active practice home."""
import argparse
from pathlib import Path
import json
import os
from random import Random
from shutil import copyfile
from tempfile import gettempdir
from time import perf_counter

import psutil
import torch

import neural_train as train
from neural_model import Agent, NeuralTeam, load_tensors, save_tensors
from neural_play import ScriptedTeam
from neural_rollouts import arrays
from neural_trials import play_match
from policy import HOME


def receipt(root, row):
    pending = root / "result.partial"
    pending.write_text(json.dumps(row, indent=2), encoding="utf-8")
    pending.replace(root / "result.json")


def freeze(home, root):
    files = ("neural-replays.json", "replay-scenes.json")
    frozen = root / "frozen"
    archive = frozen / "neural"
    archive.mkdir(parents=True)
    maintained = ("mode-champions.json", "champion.pt", "specialist-demonstrations.bin",
                  "team-demonstrations.bin")
    for name in files:
        src = home / name
        if src.is_file():
            copyfile(src, frozen / name)
    for name in maintained:
        src = home / "neural" / name
        if src.is_file():
            copyfile(src, archive / name)
    for folder in ("opponents", "league", "champions"):
        source = home / "neural" / folder
        dst = archive / folder
        dst.mkdir()
        for src in sorted(source.glob("*.pt")):
            copyfile(src, dst / src.name)
        if folder == "champions":
            for src in sorted(source.glob("*.json")):
                copyfile(src, dst / src.name)
    base = load_tensors(home / "neural" / "training.pt")
    # Neither arm streams changing replay data. Both retain the same frozen
    # replay arrays, optimizer, curriculum form and reviewed demo cache.
    base.pop("library", None)
    save_tensors(archive / "training.pt", base)
    return frozen, base


def init_arm(root, frozen, name):
    arm = root / name
    dest = arm / "neural"
    dest.mkdir(parents=True)
    for name in ("neural-replays.json", "replay-scenes.json"):
        path = frozen / name
        if path.is_file():
            copyfile(path, arm / name)
    for name in ("training.pt", "specialist-demonstrations.bin", "team-demonstrations.bin"):
        path = frozen / "neural" / name
        if path.is_file():
            copyfile(path, dest / name)
    (dest / "exhibition.disabled").touch(exist_ok=False)
    return arm


def learning(root, arm, condition, generations, report, experiment):
    trainer_rng, torch_seed = 41295, 55110
    torch.manual_seed(torch_seed)
    if experiment == "passing" and not condition:
        # Instantiate the frozen control without the new cache filter.
        from neural_examples import Examples
        load = train.Examples
        train.Examples = lambda *a, **kw: Examples(*a, **(kw | {"retained_team_passes": False}))
        try:
            trainer = train.Trainer(arm, "cpu", lambda: False, fields=12, horizon=90, workers=1)
        finally:
            train.Examples = load
    else:
        trainer = train.Trainer(arm, "cpu", lambda: False, fields=12, horizon=90, workers=1)
    trainer.rng.seed(trainer_rng)
    for i, arena in enumerate(trainer.rollouts.local.arenas):
        arena.rng.seed(7553 + i)
        arena.sim._random.seed(994 + i)
    original = trainer.rollouts.run
    def rollouts(actor, horizon, levels, context, scenes, check, prepare=None):
        changes = {"retained_team_passes": condition} if experiment == "passing" else {"save_focus": condition}
        return original(actor, horizon, levels | changes, context, scenes, check, prepare=prepare)
    trainer.rollouts.run = rollouts
    assert trainer.library is None
    initial = {k: trainer.counts[k] for k in ("generation", "steps", "updates")}
    t0 = perf_counter()
    try:
        for j in range(generations):
            trainer.generation()
            if j % 4 == 3 or j + 1 == generations:
                running = {k: trainer.counts[k] - initial[k] for k in initial}
                running["targetedStarts"] = [trainer.counts[f"focus_{s}_save_starts"] for s in (1, 2, 3)]
                running["jointPassAttempts"] = [trainer.counts[f"joint_{s}_tracked"] for s in (2, 3)]
                running["seconds"] = round(perf_counter() - t0, 1)
                report["arms"][arm.name] = running
                receipt(root, report)
                print(arm.name, json.dumps(running), flush=True)
        trainer.publish("paused")
        return trainer.agent.eval()
    finally:
        trainer.data.close()
        trainer.rollouts.close()


def read_agent(path):
    m = Agent().eval()
    m.load_state_dict(load_tensors(path)["agent"])
    return m


def pass_panel(arms):
    """Count a real reception separately from held control or a converted shot."""
    from random import Random
    from simulation import Simulation
    from neural_transfer_probe import fixture
    from neural_watch import _prepare, _play
    rows = []
    for size in (2, 3):
        for name, policy in arms.items():
            weights = arrays(policy.state_dict())
            row = dict(size=size, policy=name, starts=24, received=0, retained=0, built=0)
            for i in range(row["starts"]):
                seed, level = fixture("joint_pass", size, 1000 + i)
                sim = Simulation(seed, size, reference=True)
                start = _prepare("joint_pass", size, seed, level, {}, sim)
                passing = start[2]
                _play("joint_pass", size, start, weights, cued=False, record=False)
                row["received"] += passing.receiver is not None
                row["retained"] += passing.retained
                row["built"] += passing.retained or passing.converted or passing.onward
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--experiment", choices=("save", "passing"), default="save")
    p.add_argument("--generations", type=int, default=72)
    p.add_argument("--match-pairs", type=int, default=3)
    args = p.parse_args()
    root = args.output.resolve()
    if (not 1 <= args.generations <= 200 or not 0 <= args.match_pairs <= 8 or root.exists()
            or not root.is_relative_to(Path(gettempdir()).resolve()) or root.is_relative_to(HOME.resolve())):
        p.error("Use a new temporary experiment directory and bounded tests.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with torch.random.fork_rng(devices=[]):
        frozen, base = freeze(HOME, root)
        teacher = train.frozen_teacher()
        pool = train.historical(frozen / "neural", Random(33))
    # No live lookups after this point. Both arms use the same fixed opponents
    # and baseline scripted policy; they still train on their own decisions.
    train.historical = lambda *_: pool
    train.frozen_teacher = lambda: teacher
    report = dict(experiment=args.experiment, baseline=base["generation"], plannedPerArm=args.generations,
                  plannedMatchRows=3 * 2 * args.match_pairs, arms={}, matchRows=[])
    receipt(root, report)
    treatment = "retain_pass" if args.experiment == "passing" else "save_focus"
    control = learning(root, init_arm(root, frozen, "control"), False, args.generations, report, args.experiment)
    focus = learning(root, init_arm(root, frozen, treatment), True, args.generations, report, args.experiment)
    if args.experiment == "save" and not sum(report["arms"][treatment]["targetedStarts"]):
        raise RuntimeError("No targeted starts reached the learning arm.")
    from neural_save_focus import panel
    m = Agent().eval()
    m.load_state_dict(base["agent"])
    arms = {"base": m, "control": control, treatment: focus}
    if args.experiment == "save":
        report["savePanel"] = panel({k: arrays(v.state_dict()) for k, v in arms.items()})
    else:
        report["passPanel"] = pass_panel(arms)
    receipt(root, report)
    print(json.dumps({k: report[k] for k in ("savePanel", "passPanel") if k in report}), flush=True)
    frozen_incumbents = (240325, 240325, 275550)
    index = frozen / "neural" / "mode-champions.json"
    if index.is_file():
        data = json.loads(index.read_bytes())
        frozen_incumbents = tuple(data[str(n)]["generation"] for n in (1, 2, 3))
    for size, generation in enumerate(frozen_incumbents, 1):
        champ_file = frozen / "neural" / "champions" / f"{generation}.pt"
        champion = read_agent(champ_file) if champ_file.is_file() else m
        for i in range(args.match_pairs):
            style = ("champion", "aggressive", "defensive")[i % 3]
            for side in (0, 1):
                row = {"size": size, "seed": 851870 + i, "rival": style, "side": side}
                for name in ("control", treatment):
                    rival = NeuralTeam(champion) if style == "champion" else ScriptedTeam(style, weights=teacher)
                    parties = [NeuralTeam(arms[name]), rival]
                    if side:
                        parties.reverse()
                    scores = play_match(size, row["seed"], *parties)
                    row[name] = (scores[side], scores[1-side])
                report["matchRows"].append(row)
                receipt(root, report)
                print(json.dumps(row), flush=True)
    report["complete"] = True
    receipt(root, report)


if __name__ == "__main__":
    main()
