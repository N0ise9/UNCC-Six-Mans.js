"""Held-out diagnostics. These observations never select actions or issue approvals."""
from collections import Counter
from hashlib import sha256
import json
from random import Random

import numpy as np
import torch

from neural_features import V3_WIDTH, WIDTH
from neural_model import Agent, NeuralTeam, load_tensors
from neural_outcomes import FollowUp, HORIZON, RESULTS
from neural_play import ScriptedTeam, threat
from neural_trials import _play, reset_skill
from policy import save_snapshot
from simulation import Simulation


def _roll_buttons(agent, x, links, device):
    """Replay measured physics but feed back the model's own button history.

    Otherwise simply repeating the last recorded input would earn a match
    one tick late. Only the first row of a run gets the recorded prior.
    """
    states = x.copy()
    buttons = slice(V3_WIDTH + 5, V3_WIDTH + 8)
    timer = V3_WIDTH + 11
    predicted = np.empty((len(x), 3), np.int8)
    following = np.full(len(x), -1, np.int32)
    has_prior = np.flatnonzero(links >= 0)
    following[links[has_prior]] = has_prior
    rows = np.flatnonzero(links < 0)
    while len(rows):
        logits = agent.action_logits(torch.as_tensor(states[rows], device=device))
        predicted[rows] = logits[:, 5:].argmax(-1).cpu().numpy()
        rows = following[rows]
        rows = rows[rows >= 0]
        if not len(rows):
            break
        prior = links[rows]
        # Preserve unknowns. Each replay tick is .125 s and the signed
        # jump-duration input covers half a second. Update both time slices.
        states[rows, buttons] = np.where(x[rows, buttons] == 0, 0, 2 * predicted[prior] - 1)
        jump = states[rows, V3_WIDTH + 5]
        old = states[prior, timer]
        states[rows, timer] = np.clip(np.where(jump * old > 0, old, 0.) + .25 * jump, -1., 1.)
        states[rows, WIDTH + V3_WIDTH + 5:WIDTH + V3_WIDTH + 8] = states[prior, buttons]
        states[rows, WIDTH + timer] = old
    return predicted, states[:, buttons]


def _timing(actual, chosen, links):
    """Pair exact presses first, then consume the earliest adjacent pair once."""
    timed = int((actual & chosen).sum())
    near = timed
    unmatched = actual ^ chosen
    for i in np.flatnonzero(unmatched):
        j = links[i]
        if j >= 0 and unmatched[j] and actual[j] != actual[i]:
            unmatched[j] = unmatched[i] = False
            near += 1
    return dict(starts=int(actual.sum()), predictedStarts=int(chosen.sum()), timed=timed,
                near=near, falseStarts=int(chosen.sum()) - near)


@torch.inference_mode()
def button_counts(agent, data, device, generation):
    """Held-out contact timing. Unknowns and air roll are not ground slides."""
    if data._check is None:
        return None
    x, labels = data._check[:2]
    links = getattr(data, "check_links", None)
    if links is None:
        links = np.full(len(x), -1, np.int32)
    predicted, prior = _roll_buttons(agent, x, links, device)
    rows = []
    for size in (1, 2, 3):
        for index, button in enumerate(("jump", "boost", "powerslide"), 5):
            valid = (x[:, 4] == (size - 1) / 2) & (labels[:, index] >= 0)
            if button == "powerslide":
                valid &= x[:, 35] == 1  # Air roll can share the same button.
            active = valid & (labels[:, index] == 1)
            chosen = valid & (predicted[:, index - 5] == 1)
            recorded_edge = active & (x[:, V3_WIDTH + index] == -1)
            chosen_edge = chosen & (prior[:, index - 5] == -1)
            rows.append(dict(size=size, button=button, observed=int(valid.sum()), active=int(active.sum()),
                             predicted=int(chosen.sum()), matched=int((active & chosen).sum()),
                             **_timing(recorded_edge, chosen_edge, links)))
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
    agent.load_state_dict(record.get("playing", record["agent"]))
    policy = NeuralTeam(agent.eval())
    rows = []
    for size in (1, 2, 3):
        for skill in ("ground", "wall", "aerial", "defense", "kickoff"):
            counts = Counter(follow_trial(policy, size, skill, i, stop) for i in range(6))
            rows.append(dict(size=size, skill=skill, **{k: counts[k] for k in (*RESULTS, "missed")}))
    if not stop():
        save_snapshot(path, dict(version=1, generation=gen, rows=rows,
                                 previous={k: prior[k] for k in ("generation", "rows")} if prior else None))


def measure_transfer(root, stop):
    """Score a single frozen model. Never train or qualify on these fixtures."""
    from neural_transfer_probe import DEFAULT_SKILLS, VERSION, _score
    path = root / "transfer-panel.json"
    try:
        prior = json.loads(path.read_bytes())
    except (OSError, ValueError):
        prior = None
    if not (isinstance(prior, dict) and prior.get("version") == VERSION and prior.get("skillRules") == 2
            and type(prior.get("generation")) is int and isinstance(prior.get("rows"), list)):
        prior = None
    record = load_tensors(root / "training.pt")
    gen = record["generation"]
    if prior and gen < prior["generation"] + 1000:
        return
    weights = {k: t.cpu().numpy() for k, t in record.get("playing", record["agent"]).items()}
    rows = []
    pairs = 10
    for skill in (*DEFAULT_SKILLS, "wall", "aerial"):
        for size in (2, 3):
            score, _ = _score(weights, skill, size, pairs, stop)
            rows.append(dict(size=size, skill=skill, pairs=pairs, **score))
    if not stop():
        save_snapshot(path, dict(version=VERSION, skillRules=2, generation=gen, rows=rows,
                                 previous={k: prior[k] for k in ("generation", "rows")} if prior else None))
