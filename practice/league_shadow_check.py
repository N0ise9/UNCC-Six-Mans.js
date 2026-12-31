"""Matched physics starts for training proposals and independent evaluation."""
import torch

from gpu_match import HZ
from league_branches import COPIES
from league_shadow import SLOTS, PLAYS
from league_rewards import score_change
from match_freedom import _parameters


def _qualified(rows, steps, ids, kinds):
    """Reject a whole group if any twin failed to reach the required situation."""
    if not steps:
        return torch.ones(len(ids), dtype=torch.bool, device=ids.device)
    # Warmup is real physics. A goal, demolition or early touch changes the
    # question. Do not score it as a training failure or an easy success.
    active = torch.stack([row.active for row in rows[:steps+1]]).all(0)
    interrupted = torch.stack([row.terminal for row in rows[:steps]]).any(0)
    touch = torch.stack([row.x[:, 14] > .5 for row in rows[1:steps+1]]).any(0)
    valid = (active & ~interrupted & ~touch).view(len(ids), -1).all(1)
    x = rows[steps].x[ids]
    z = x[..., 2]*2050.
    ball_z = z+x[..., 17]*2050.
    aerial = (x[..., 11] < .5) & (z >= 140.) & (ball_z >= 310.)
    # Feature 27 comes from the simulator's unchallenged goal forecast.
    defense = (x[..., 27] > .5) & (x[..., 19] < 0.)
    is_air = torch.tensor([kind == "aerial" for kind in kinds], device=ids.device)
    return valid & torch.where(is_air[:, None], aerial, defense).all(1)


def _simulate(practice, student, probe, seed, copies, plan, *, start=0, stop=None,
              capture=False, with_goals=False, evidence=None):
    """The first copy is a reactive driver. Only focal alternatives can change."""
    (state, clock), info = probe.prepared
    total, cars = len(info.actors), info.mode*2
    stop = total if stop is None else stop
    count = stop-start
    if (not 0 <= start < stop <= total or len(state) != total*COPIES or len(clock) != len(state)
            or any(not 0 <= seat < cars for seat in info.actors)):
        raise ValueError("Expected one focal seat per replay group")
    device = state.device
    # Reuse the same physical reset, previous command and pre-action memory
    # for every car in each copy, including both teammates and opponents.
    prior, previous = probe.seats()
    groups = torch.arange(count, device=device)
    origin = ((groups+start)*COPIES).repeat_interleave(copies)
    initial = state.index_select(0, origin), clock.index_select(0, origin)
    prior = prior.unflatten(0, (len(state), cars)).index_select(0, origin).flatten(0, 1)
    previous = previous.index_select(0, origin)
    baseline = groups*(copies*cars)+torch.as_tensor(info.actors[start:stop], device=device)
    ids = baseline[:, None]+torch.arange(copies, device=device)*cars
    proposed = ids[:, 1:]
    setup = getattr(probe, "warmup", None)
    if setup is not None:
        if (setup.shape != (total, 14, 8) or setup.device != device or
                any(k not in ("aerial", "defense") for k in info.kinds)):
            raise ValueError("Invalid planning setup")
        setup = setup[start:stop]
    steps = 0 if setup is None else setup.shape[1]//2
    slot = -2*steps
    inputs = changed = commands = None

    def drive(x, history):
        nonlocal slot, inputs, changed, commands
        # The model already conditioned the axes on its deterministic buttons.
        raw, hidden = student.model(x, history)
        mean, _, shift = _parameters(raw, torch.tanh)
        action = torch.cat((mean.clamp(-1., 1.), (shift+student.bias >= 0).float()), -1)
        if slot < 0:
            action[ids] = setup[:, slot+2*steps, None, :]
            slot += 1
            return action
        if slot == 0:
            inputs = x[baseline], hidden[baseline], action[baseline]
            commands, changed = plan(*inputs)
            if commands.shape != (count, copies-1, SLOTS, 8) or commands.device != device:
                raise ValueError("Expected six controls per proposed play")
        # Alternate ordinary and midpoint calls. Even during the intervention
        # every other car sees its own evolving field and reacts independently.
        if slot < SLOTS:
            prefix = commands[:, :, slot]
            if changed is not None:
                prefix = torch.where(changed[..., None], prefix, action[proposed])
            action[proposed] = prefix
        slot += 1
        return action

    # The extra observation is needed only for the two-second motion label.
    # Neither its reward nor the setup's rewards belong in the comparison.
    scores = [] if with_goals else None
    credits = [] if evidence is not None else None
    rows, _ = practice.play({"large": student}, info.mode, initial, seed, steps+2*HZ+int(capture),
                            prior=prior, previous=previous, review=drive, scores=scores, credits=credits)
    keep = _qualified(rows, steps, ids, info.kinds[start:stop] if steps else ())
    samples = rows[steps:] if capture else None
    rows = rows[steps:steps+2*HZ]
    earned = torch.stack([row.earned for row in rows])[:, ids]
    active = torch.stack([row.active for row in rows])[:, ids]
    terminal = torch.stack([row.terminal for row in rows])[:, ids]
    # Include the goal/demo reward itself. Later resets or respawns never
    # resume credit, even when only one side of the comparison has ended.
    valid = active.clone()
    valid[1:] &= (terminal[:-1] | ~active[:-1]).cumsum(0) == 0
    totals = earned.masked_fill(~valid, 0.).sum(0)
    goals = None
    if with_goals:
        # A demo ends personal credit, but the match continues. Include the
        # first team goal even if the focal car is still waiting to respawn.
        blue = torch.stack(scores[steps:steps+2*HZ]).view_as(valid)
        side = 1-2*(baseline % cars >= info.mode).long()
        first = (blue != 0) & ((blue != 0).cumsum(0) == 1)
        scored = blue.masked_fill(~first, 0.).long()*side[None, :, None]
        goals = scored.sum(0)
        missing = scored.masked_fill(valid, 0).sum(0)
        # A goal during forced absence has exactly the same lead adjustment
        # as one scored while the car was active, including replay starts.
        delta = torch.stack((missing > 0, missing < 0), -1).float()
        prior_score = initial[1][:, 1:3].reshape(count, copies, 2)
        ours = torch.where(side[:, None, None] > 0, prior_score, prior_score.flip(-1))
        totals = totals+score_change(ours+delta, delta, torch.zeros_like(delta))[..., 0]
        if evidence is not None:
            evidence.update(credits=torch.stack(credits[steps:steps+2*HZ]), ids=ids,
                            score_events=scores[steps:],
                            goals=goals, valid=valid, scored=first)
    return inputs, commands, changed, totals, keep, samples, goals


@torch.no_grad()
def train_pairs(practice, student, handover, seed, propose, *, capture=None, lessons=False):
    """Fit only from training handovers. Return three prefixes, four raw returns.

    No replay action after the reset participates. Copy zero drives freely on
    every slot. Each other copy returns to the same driver after 200 ms.
    """
    if getattr(handover, "held_out", False):
        raise ValueError("Held-out starts cannot supply planner training examples")
    if lessons and (capture is None or getattr(handover, "held_out", None) is not False):
        raise ValueError("Driver lessons require an explicit training split and outcome capture")
    if handover.prepared is None:
        return None
    device = handover.prepared[0][0].device

    def alternatives(x, hidden, action):
        commands = propose(x, hidden, action).detach()
        if commands.device != x.device or commands.shape != (len(x), COPIES-1, SLOTS, 8):
            raise ValueError("Expected three proposals per training origin")
        commands = commands.to(dtype=action.dtype)
        buttons = commands[..., 5:]
        if not ((commands[..., :5].abs() <= 1.).all() & ((buttons == 0.) | (buttons == 1.)).all()):
            raise ValueError("Invalid proposed controls")
        return commands, None

    # A stochastic generator may sample several plays. Isolate those draws
    # from both PPO and the next replay, even if a proposal fails validation.
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        inputs, commands, _, totals, keep, rows, _ = _simulate(
            practice, student, handover, seed, COPIES, alternatives, capture=capture is not None,
            with_goals=lessons, evidence=capture if lessons else None)
    if not totals.isfinite().all():
        raise ValueError("Invalid training simulation reward")
    if capture is not None:
        capture.update(rows=rows, keep=keep)
    if getattr(handover, "warmup", None) is None:
        return (*inputs, commands, totals)
    selected = keep.nonzero().flatten()
    if not len(selected):
        return None
    return tuple(t.index_select(0, selected) for t in (*inputs, commands, totals))


@torch.no_grad()
def evaluate_all(practice, student, probe, seed, rank, *, with_goals=False, observe=None):
    """Run every unchosen option too, even when the planner retained the driver."""
    if getattr(probe, "held_out", True) is False:
        raise ValueError("Training starts cannot supply held-out comparisons")
    info = probe.prepared[1]
    kinds, picks, outcomes, goals = [], [], [], []
    choice = None

    def decision(x, hidden, action):
        nonlocal choice
        choice, commands = rank(x, hidden, action)
        if (choice.shape != (len(x),) or choice.dtype != torch.long or choice.device != x.device
                or commands.shape != (len(x), PLAYS, SLOTS, 8) or commands.device != x.device):
            raise ValueError("Expected a pick and all seven alternatives per start")
        # Slot zero drives freely. Its displayed constant-input forecast is
        # never substituted for its reactive controls.
        return commands[:, 1:], None

    # Respect the 64-field physics graph, even for 16 replay origins.
    size = 64//PLAYS
    for start in range(0, len(info.actors), size):
        stop = min(len(info.actors), start+size)
        _, _, _, totals, keep, rows, score = _simulate(
            practice, student, probe, seed, PLAYS, decision, start=start, stop=stop,
            capture=observe is not None, with_goals=with_goals)
        if observe is not None:
            observe(rows, keep, info.mode, info.actors[start:stop])
        source = (info.kinds if getattr(probe, "warmup", None) is not None
                  else getattr(info, "review_kinds", None))
        labels = source[start:stop] if source else ("ground",)*(stop-start)
        selected = keep.nonzero().flatten()
        kinds.extend(labels[i] for i in selected.tolist())
        picks.append(choice.index_select(0, selected))
        outcomes.append(totals.index_select(0, selected))
        if with_goals:
            goals.append(score.index_select(0, selected))
    result = kinds, torch.cat(picks), torch.cat(outcomes)
    return (*result, torch.cat(goals)) if with_goals else result


@torch.no_grad()
def evaluate(practice, student, probe, seed, select):
    """Return only paired counts. Nothing observed here can become a training row."""
    if probe.prepared is None:
        return dict(origins=0, changed=0, won=0, lost=0, tied=0)

    def decision(x, hidden, action):
        choice, commands = select(x, hidden, action)
        if (choice.shape != (len(x),) or choice.dtype != torch.long or choice.device != x.device
                or commands.shape != (len(x), SLOTS, 8) or commands.device != x.device):
            raise ValueError("Expected one choice and six controls per replay group")
        return commands[:, None], choice[:, None] != 0

    _, _, changed, totals, _, _, _ = _simulate(practice, student, probe, seed, 2, decision)
    changed = changed[:, 0]
    delta = totals[:, 1]-totals[:, 0]
    n, won, lost, invalid = torch.stack((changed.sum(), (changed & (delta > .001)).sum(),
                                        (changed & (delta < -.001)).sum(),
                                        (~delta.isfinite()).sum())).tolist()
    if invalid:
        raise ValueError("Invalid held-out simulation reward")
    return dict(origins=len(totals), changed=n, won=won, lost=lost, tied=n-won-lost)
