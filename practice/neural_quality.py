"""Held-out diagnostics. These observations never select actions or issue approvals."""
from collections import Counter
from hashlib import sha256
import json
from random import Random

import numpy as np
import torch

from neural_features import V3_WIDTH
from neural_model import Agent, NeuralTeam, load_tensors
from neural_outcomes import FollowUp, HORIZON, RESULTS
from neural_play import ScriptedTeam, threat
from neural_trials import _play, reset_skill
from policy import save_snapshot
from simulation import Simulation


@torch.inference_mode()
def button_counts(agent, data, device, generation):
    """Count active samples once, ignoring unknown buttons and true negatives."""
    if data._check is None:
        return None
    x, labels = data._check[:2]
    predicted = agent.action_logits(torch.as_tensor(x, device=device)).argmax(-1).cpu().numpy()
    rows = []
    for size in (1, 2, 3):
        for index, button in enumerate(("jump", "boost", "powerslide"), 5):
            valid = (x[:, 4] == (size - 1) / 2) & (labels[:, index] >= 0)
            if button == "powerslide":
                valid &= x[:, 35] == 1  # Air roll can share the same button.
            active = valid & (labels[:, index] == 1)
            chosen = valid & (predicted[:, index] == 1)
            # A held jump should not hide a failure to start the jump.
            released = x[:, V3_WIDTH + index] == -1
            rows.append(dict(size=size, button=button, observed=int(valid.sum()), active=int(active.sum()),
                             predicted=int(chosen.sum()), matched=int((active & chosen).sum()),
                             predictedStarts=int((released & chosen).sum()),
                             starts=int((released & active).sum()),
                             timed=int((released & active & chosen).sum())))
    return dict(generation=generation, rows=rows)


def follow_trial(policy, size, skill, index, stop):
    """Same starts across generations, with up to two seconds after a contact."""
    seed = (1 << 104) | int.from_bytes(sha256(f"follow-v1/{size}/{skill}/{index}".encode()).digest()[:8], "big")
    sim = Simulation(seed, size, reference=True)
    slot = index % (2 * size)
    reset_skill(sim, size, slot, skill, Random(seed), (.2, .55, .9)[index // 2 % 3])
    opponent = ScriptedTeam(("control", "aggressive", "defensive")[(index // 2 + size) % 3])
    teams = (opponent, policy) if slot % 2 else (policy, opponent)
    before = sim.frame(slot)
    follow = None
    for tick, (_, goal, touches) in enumerate(_play(sim, size, teams, stop, 4 * (75 + HORIZON)), 1):
        frame = sim.frame(slot)
        if follow is None:
            if touches[slot]:
                follow = FollowUp(before, frame, tick, threat)
            elif tick >= 75 or goal:
                return "missed"
        if follow is not None:
            teammate = any(hit and i != slot and i % 2 == slot % 2 for i, hit in enumerate(touches))
            rival = any(touches[1 - slot % 2::2])
            diff = frame.scores[slot % 2] - frame.scores[1 - slot % 2] if goal else 0
            outcome = follow.advance(frame, tick, teammate, rival, diff, False, threat)
            if outcome:
                return outcome[0]
        before = frame
    return "interrupted"


def measure_panel(root, stop):
    """One small, repeatable benchmark alongside the fresh qualification starts."""
    path = root / "quality-panel.json"
    prior = {}
    if path.exists():
        try:
            prior = json.loads(path.read_bytes())
        except (OSError, ValueError):
            pass
    if not isinstance(prior, dict) or prior.get("version") != 1:
        prior = {}
    record = load_tensors(root / "training.pt")
    gen = record["generation"]
    if prior and gen < prior["generation"] + 1000:
        return
    agent = Agent()
    agent.load_state_dict(record["agent"])
    policy = NeuralTeam(agent.eval())
    rows = []
    for size in (1, 2, 3):
        for skill in ("ground", "wall", "aerial", "defense", "kickoff"):
            counts = Counter(follow_trial(policy, size, skill, i, stop) for i in range(6))
            rows.append(dict(size=size, skill=skill, **{k: counts[k] for k in (*RESULTS, "missed")}))
    if not stop():
        save_snapshot(path, dict(version=1, generation=gen, rows=rows,
                                 previous={k: prior[k] for k in ("generation", "rows")} if prior else None))
