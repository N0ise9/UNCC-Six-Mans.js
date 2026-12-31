"""Held-out physics comparison of a proposed prefix against ordinary driving."""
import torch

from gpu_match import HZ
from league_branches import COPIES
from league_shadow import SLOTS
from match_freedom import _parameters


@torch.no_grad()
def evaluate(practice, student, probe, seed, select):
    """Return only paired counts. Nothing observed here can become a training row."""
    if probe.prepared is None:
        return dict(origins=0, changed=0, won=0, lost=0, tied=0)
    (state, clock), info = probe.prepared
    count, cars = len(info.actors), info.mode*2
    if (not count or len(state) != count*COPIES or len(clock) != len(state)
            or any(not 0 <= seat < cars for seat in info.actors)):
        raise ValueError("Expected one focal seat per held-out replay group")
    device = state.device
    # Reuse the same physical reset, previous command and pre-action memory
    # for every car in the pair, including both teammates and opponents.
    prior, previous = probe.seats()
    groups = torch.arange(count, device=device)
    origin = (groups*COPIES).repeat_interleave(2)
    initial = state.index_select(0, origin), clock.index_select(0, origin)
    prior = prior.unflatten(0, (len(state), cars)).index_select(0, origin).flatten(0, 1)
    previous = previous.index_select(0, origin)
    baseline = groups*(2*cars)+torch.as_tensor(info.actors, device=device)
    proposed = baseline+cars
    slot = 0
    changed = commands = None

    def drive(x, history):
        nonlocal slot, changed, commands
        # The model already conditioned the axes on its deterministic buttons.
        raw, hidden = student.model(x, history)
        mean, _, shift = _parameters(raw, torch.tanh)
        action = torch.cat((mean.clamp(-1., 1.), (shift+student.bias >= 0).float()), -1)
        if slot == 0:
            choice, commands = select(x[baseline], hidden[baseline], action[baseline])
            if (choice.shape != (count,) or choice.dtype != torch.long or choice.device != device
                    or commands.shape != (count, SLOTS, 8) or commands.device != device):
                raise ValueError("Expected one choice and six controls per replay group")
            changed = choice != 0
        # Alternate ordinary and midpoint calls. Even during the intervention
        # every other car sees its own evolving field and reacts independently.
        if slot < SLOTS:
            action[proposed] = torch.where(changed[:, None], commands[:, slot], action[proposed])
        slot += 1
        return action

    rows, _ = practice.play({"large": student}, info.mode, initial, seed, 2*HZ,
                            prior=prior, previous=previous, review=drive)
    ids = torch.stack((baseline, proposed), 1)
    earned = torch.stack([row.earned for row in rows])[:, ids]
    active = torch.stack([row.active for row in rows])[:, ids]
    terminal = torch.stack([row.terminal for row in rows])[:, ids]
    # Include the goal/demo reward itself. Later resets or respawns never
    # resume credit, even when only one side of the comparison has ended.
    valid = active.clone()
    valid[1:] &= (terminal[:-1] | ~active[:-1]).cumsum(0) == 0
    totals = earned.masked_fill(~valid, 0.).sum(0)
    delta = totals[:, 1]-totals[:, 0]
    n, won, lost, invalid = torch.stack((changed.sum(), (changed & (delta > .001)).sum(),
                                        (changed & (delta < -.001)).sum(),
                                        (~delta.isfinite()).sum())).tolist()
    if invalid:
        raise ValueError("Invalid held-out simulation reward")
    return dict(origins=count, changed=n, won=won, lost=lost, tied=n-won-lost)
