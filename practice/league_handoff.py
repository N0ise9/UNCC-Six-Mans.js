"""Check the deployed replay driver before drawing any promotion games."""
from dataclasses import replace

import numpy as np

from competitive_checks import driver
from match_exchange import values
from match_freedom import PRESSES, _parameters, sample
from match_moves import SPAWNS


# Fixed calibration layouts independent of the exam draw. Use the actual
# team-relative spawn reported by RocketSim, even if its seed mapping changes.
LAYOUTS = ((1, (0, 1, 2, 5, 6)), (2, (0, 2, 9, 16)), (3, (0, 1)))


def verify(learner, actor):
    """Catch stale exports, missing channels, changed biases or a lost midpoint."""
    import torch
    if (not actor.precision or not np.array_equal(learner.driver.bias.detach().cpu().numpy(), PRESSES)
            or any(not np.array_equal(p.detach().cpu().numpy(), w)
                   for p, w in zip(learner.candidate.parameters(), actor.weights, strict=True))):
        raise ValueError("Exam driver differs from the replay candidate")
    x = learner.probe
    if x is None:
        # A restart can be due for a check before receiving the first batch.
        # The exact parameter and cadence checks above still apply.
        return dict(decisions=0)
    with torch.no_grad():
        axes, _, shift = _parameters(learner.candidate(x), torch.tanh)
        axes = axes.clamp(-1., 1.).cpu().numpy()
        logits = (shift+learner.driver.bias).cpu().numpy()
    rows = x.cpu().numpy()
    actual = np.asarray([values(sample(actor, row, None)[0]) for row in rows])
    err = float(np.abs(actual[:, :5]-axes).max())
    changed = actual[:, 5:] != (logits >= 0)
    # Float32 reduction order differs between CUDA and the CPU workers.
    if (not np.isfinite(logits).all() or not err <= .0001 or
            (changed & (np.abs(logits) > .0001)).any()):
        raise ValueError("Replay controls changed during exam export")
    return dict(decisions=len(rows), midpoints=int(rows[:, 193].sum()),
                maxAnalogError=err, buttonDifferences=int(changed.sum()))


def _opening(actor, rival, size, seed, side):
    from match_exchange import Exercise
    from match_free_play import _rollout
    from match_regulation import SECONDS
    exercise = Exercise("kickoff", "regulation", "self", weights=rival)
    match = _rollout(None, None, actor, size, side, exercise, seed, SECONDS,
                     False, False, 0, exam_interval=120, league=True, score_only=True,
                     opening_probe=True)
    try:
        result = next(match)
        return result["spawn"], result["kickoffs"]
    finally:
        match.close()


def openings(actor, rival):
    """Release the taker's saved run only where the learned approach works.

    Compare the exact same driver with and without the launch, including its
    subsequent control of the ball. A teammate keeps the normal support role.
    """
    direct = replace(actor, moves=replace(actor.moves, direct_spawns=(1 << len(SPAWNS))-1))
    eligible, rejected = set(), set()
    games = contested = 0
    for size, seeds in LAYOUTS:
        for seed in seeds:
            for side in (0, 1):
                line, learned = _opening(direct, rival, size, seed, side)
                if line not in SPAWNS or learned["games"] != 1:
                    raise ValueError("Unexpected replay kickoff calibration")
                games += 1
                if learned["stalled"] or learned["unanswered"] or not learned["takerContested"]:
                    rejected.add(line)
                    continue
                contested += 1
                if line in rejected:
                    continue
                other, prior = _opening(actor, rival, size, seed, side)
                if other != line or prior["games"] != 1:
                    raise ValueError("Unmatched replay kickoff calibration")
                if learned["wins"]-learned["losses"] < prior["wins"]-prior["losses"]:
                    rejected.add(line)
                else:
                    eligible.add(line)
    selected = sorted(eligible-rejected)
    mask = sum(1 << SPAWNS.index(x) for x in selected)
    return mask, dict(attempts=games, contested=contested, direct=selected)


def prepare(learner, packet, champion):
    """Freeze the choice once. Confirmation, resume and promotion reuse it."""
    actor = driver(packet)
    audit = verify(learner, actor)
    mask, audit["kickoffs"] = openings(actor, driver(champion))
    return dict(packet, directSpawns=mask, handoff=audit)
