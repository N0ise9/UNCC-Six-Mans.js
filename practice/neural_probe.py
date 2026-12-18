"""Read-only, paired RocketSim skill diagnostics. Never used by the promotion gate."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import torch

import neural_trials as trials
from neural_model import Agent, NeuralTeam, load_tensors
from neural_play import ScriptedTeam, frozen_teacher
from policy import HOME


def starts(size, skill, count):
    for i in range(count):
        key = f"probe-v1/{size}/{skill}/{i}".encode()
        seed = (1 << 96) | int.from_bytes(sha256(key).digest()[:8], "big")
        yield seed, i % (2 * size), (.15, .5, .85)[i // 2 % 3], ("aggressive", "defensive")[i // 2 % 2]


class GroundProbe:
    def __init__(self, team, slot, totals):
        self.team, self.slot, self.totals = team, slot, totals
        self.touched = self.first_seen = False
        self.play = trials._play

    def __call__(self, frames, reset):
        controls = self.team(frames, reset)
        index = self.slot // 2
        car = frames[index].me
        if car.grounded and not car.demolished and not self.touched:
            action = controls[index]
            self.totals["actions"] += 1
            self.totals["left" if action.steer < -.33 else "right" if action.steer > .33 else "straight"] += 1
            self.totals["reverse" if action.throttle < -.33 else "forward" if action.throttle > .33 else "coast"] += 1
            for button in ("jump", "boost", "handbrake"):
                self.totals[button] += int(getattr(action, button))
        return controls

    def watch(self, sim, *args, **kwargs):
        # Observe post-step hits even when success immediately ends the trial.
        start = sim.frame(self.slot)
        for count, goal, hits in self.play(sim, *args, **kwargs):
            if any(hits) and not self.first_seen:
                self.first_seen = True
                self.totals["first"] += int(hits[self.slot])
            if hits[self.slot] and not self.touched:
                self.touched = True
                self.totals["touch"] += 1
                self.totals["first_shot"] += int(trials.skill_success("ground", start, sim.frame(self.slot), True))
            yield count, goal, hits


def compare(checkpoint, count):
    state = load_tensors(checkpoint)
    agent = Agent()
    agent.load_state_dict(state["agent"])
    weights = frozen_teacher()
    digest = sha256(json.dumps(weights, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    print(f'Probe v1  generation {state["generation"]}  scripted {digest}  {count} trials per skill and size')
    policies = {"neural": NeuralTeam(agent.eval()), "scripted": ScriptedTeam("current", weights=weights)}
    rivals = {style: ScriptedTeam(style) for style in ("aggressive", "defensive")}
    ground = {name: Counter() for name in policies}
    print("Skill successes by size (1v1, 2v2, 3v3), total. Ground success is a projected shot on target.")
    for skill in trials.SKILLS:
        wins = {name: Counter() for name in policies}
        aerials = {name: Counter() for name in policies}
        for size in (1, 2, 3):
            for seed, slot, level, style in starts(size, skill, count):
                for name, team in policies.items():
                    args = size, seed, slot, skill
                    if skill == "ground":
                        probe = GroundProbe(team, slot, ground[name])
                        with patch.object(trials, "_play", probe.watch):
                            ok = trials.run_skill(*args, probe, rivals[style], difficulty=level)
                    else:
                        ok = trials.run_skill(*args, team, rivals[style], difficulty=level)
                    wins[name][size] += int(ok)
                    if skill == "aerial":
                        start = "midair" if level < .5 else "ground launch"
                        aerials[name][start] += int(ok)
                        aerials[name][start + " trials"] += 1
        for name, row in wins.items():
            print(f"{skill:9} {name:8} {row[1]:3} {row[2]:3} {row[3]:3}  {row.total()}/{3*count} ({row.total()/(3*count):.1%})")
            if skill == "aerial":
                for start in ("midair", "ground launch"):
                    print(f"  {start} {aerials[name][start]}/{aerials[name][start + ' trials']}")
    for name, row in ground.items():
        print(name, "ground contacts (first includes ties in the same control interval)")
        for key, label in (("first", "first to ball"), ("touch", "any personal contact"),
                           ("first_shot", "first personal touch on target")):
            print(f"  {label} {row[key]}/{3*count} ({row[key]/(3*count):.1%})")
        n = row["actions"]
        print(f"  {n} grounded decisions up to first personal contact")
        for key in ("left", "straight", "right", "reverse", "coast", "forward", "jump", "boost", "handbrake"):
            print(f"  {key} {row[key]/n:.1%}" if n else f"  {key} n/a")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=HOME / "neural" / "training.pt")
    parser.add_argument("--trials", type=int, default=12)
    args = parser.parse_args()
    if args.trials < 6 or args.trials % 2:
        parser.error("Use an even number of trials, at least six")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    compare(args.checkpoint, args.trials)


if __name__ == "__main__":
    main()
