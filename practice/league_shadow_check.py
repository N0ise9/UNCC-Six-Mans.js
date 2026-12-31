"""Matched physics starts for training proposals and independent evaluation."""
import torch

from gpu_match import HZ
from league_branches import COPIES
from league_shadow import SLOTS
from match_freedom import _parameters


def _simulate(practice, student, probe, seed, copies, plan):
    """The first copy is a reactive driver. Only focal alternatives can change."""
    (state, clock), info = probe.prepared
    count, cars = len(info.actors), info.mode*2
    if (not count or len(state) != count*COPIES or len(clock) != len(state)
            or any(not 0 <= seat < cars for seat in info.actors)):
        raise ValueError("Expected one focal seat per replay group")
    device = state.device
    # Reuse the same physical reset, previous command and pre-action memory
    # for every car in each copy, including both teammates and opponents.
    prior, previous = probe.seats()
    groups = torch.arange(count, device=device)
    origin = (groups*COPIES).repeat_interleave(copies)
    initial = state.index_select(0, origin), clock.index_select(0, origin)
    prior = prior.unflatten(0, (len(state), cars)).index_select(0, origin).flatten(0, 1)
    previous = previous.index_select(0, origin)
    baseline = groups*(copies*cars)+torch.as_tensor(info.actors, device=device)
    ids = baseline[:, None]+torch.arange(copies, device=device)*cars
    proposed = ids[:, 1:]
    slot = 0
    inputs = changed = commands = None

    def drive(x, history):
        nonlocal slot, inputs, changed, commands
        # The model already conditioned the axes on its deterministic buttons.
        raw, hidden = student.model(x, history)
        mean, _, shift = _parameters(raw, torch.tanh)
        action = torch.cat((mean.clamp(-1., 1.), (shift+student.bias >= 0).float()), -1)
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

    rows, _ = practice.play({"large": student}, info.mode, initial, seed, 2*HZ,
                            prior=prior, previous=previous, review=drive)
    earned = torch.stack([row.earned for row in rows])[:, ids]
    active = torch.stack([row.active for row in rows])[:, ids]
    terminal = torch.stack([row.terminal for row in rows])[:, ids]
    # Include the goal/demo reward itself. Later resets or respawns never
    # resume credit, even when only one side of the comparison has ended.
    valid = active.clone()
    valid[1:] &= (terminal[:-1] | ~active[:-1]).cumsum(0) == 0
    return inputs, commands, changed, earned.masked_fill(~valid, 0.).sum(0)


@torch.no_grad()
def train_pairs(practice, student, handover, seed, propose):
    """Fit only from training handovers. Return three prefixes, four raw returns.

    No replay action after the reset participates. Copy zero drives freely on
    every slot. Each other copy returns to the same driver after 200 ms.
    """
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
        inputs, commands, _, totals = _simulate(practice, student, handover, seed, COPIES, alternatives)
    if not totals.isfinite().all():
        raise ValueError("Invalid training simulation reward")
    return (*inputs, commands, totals)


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

    _, _, changed, totals = _simulate(practice, student, probe, seed, 2, decision)
    changed = changed[:, 0]
    delta = totals[:, 1]-totals[:, 0]
    n, won, lost, invalid = torch.stack((changed.sum(), (changed & (delta > .001)).sum(),
                                        (changed & (delta < -.001)).sum(),
                                        (~delta.isfinite()).sum())).tolist()
    if invalid:
        raise ValueError("Invalid held-out simulation reward")
    return dict(origins=len(totals), changed=n, won=won, lost=lost, tied=n-won-lost)
