"""Select demonstrations on device. Only compact, successful windows leave it."""
import torch

from match_policy import BASE_WIDTH, N
from match_retention import FOLLOW, LENGTH


@torch.no_grad()
def remember(memory, batch, size):
    """Keep one clean shot per wave at most. Never treat an exam as practice."""
    hit = batch.touched.bool()
    ticks, seats = hit.shape
    if size not in (1, 2, 3) or seats % size or ticks <= LENGTH:
        raise ValueError("Invalid practice window")
    device = hit.device
    clock = torch.arange(ticks, device=device)[:, None]
    end = torch.where(batch.terminal, clock, ticks).amin(0)
    # Only the final uncontested strike before the first goal can be credited.
    # If the shot was redirected by any other car, the evidence is ambiguous.
    team = hit.reshape(ticks, -1, size).sum(-1).repeat_interleave(size, dim=1)
    contacts = (team > 0) | batch.contested
    last = torch.where(contacts & (clock <= end), clock, -1).amax(0)
    goal = (batch.goals & ~batch.conceded & (clock == end)).any(0)
    viable = goal & (last >= LENGTH-1) & (last < end) & (end-last <= FOLLOW)
    seat = torch.arange(seats, device=device)
    strike = last.clamp(0, ticks-2)
    viable &= hit[strike, seat] & (team[strike, seat] == 1) & ~batch.contested[strike, seat]
    if hasattr(batch, "learner"):
        # A flexible seat can be driven by a frozen rival. Ownership is
        # constant up to the first terminal, including the credited strike.
        viable &= batch.learner[strike, seat]
    # Coordinate 19 is ball velocity towards the opposing goal for both teams.
    speed = batch.x[strike+1, seat, 19]*6000.
    added = speed-batch.x[strike, seat, 19]*6000.
    viable &= (speed > 1000.) & (added > 300.)
    begin = (strike-LENGTH+1).clamp_min(0)
    def clean(mask):
        counts = mask.int().cumsum(0)
        return counts[strike, seat] == counts[begin, seat]-mask[begin, seat].int()
    viable &= clean(batch.x[..., 13].bool() | batch.contested)
    viable &= ~clean(batch.policy)  # include at least one independently driven input
    score = torch.where(viable, added, -1.)
    best = score.argmax()
    if score.gather(0, best.view(1)).item() <= 0.:
        return 0
    window = begin.gather(0, best.view(1))+torch.arange(LENGTH, device=device)
    index = best.expand_as(window)
    obs = batch.x[window, index]
    obs[:, BASE_WIDTH-N:BASE_WIDTH] = 0
    obs[:, -8:] = 0
    actions = batch.executed[window, index]
    if not actions.any().item():
        return 0
    before = memory.accepted
    memory.admit("autonomous", "shot", obs.half().cpu().numpy(), actions.float().cpu().numpy())
    return memory.accepted-before
