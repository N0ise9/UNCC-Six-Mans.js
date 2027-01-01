"""Transfer successful training actions to the same policy used in exams and LAN."""
import torch
from torch.nn import functional as F

from gpu_match import HZ
from league_design_lessons import joint_raw
from league_rewards import KEYS
from match_freedom import _parameters


def lineups(fields, size, device):
    """Per twelve fields: nine exploring, one mixed each way, one competitive.

    Team assignments stay fixed across goals and optimization windows. Small
    test arenas keep the original all-sampled schedule.
    """
    pairs = fields//12
    first = fields-3*pairs
    group = torch.arange(fields, device=device)-first
    sides = torch.stack((((group >= 0) & (group < pairs)) | (group >= 2*pairs),
                         group >= pairs), 1)
    return first, sides.repeat_interleave(size, 1)


def second_jump_choice(x):
    """Airborne with a jump available and the jump button released."""
    return (x[:, 11] < .5) & (x[:, -9] > .5) & (x[:, -12] == 0.)


def transition_loss(raw, bias, previous, target, observed, *, state=None):
    """Penalize missed starts AND releases on the competitive decision boundary.

    Learn the margin from the car's actual context, including the planner's
    feedback. Never lower a global button threshold or treat a forecast of a
    later press as evidence that pressing now would be correct. A prior
    overwritten by replay augmentation is not a real transition label.
    """
    logits = _parameters(raw, torch.tanh)[2]+bias
    known = (previous == observed) & target.isfinite() & ((previous == 0) | (previous == 1))
    change = known & (previous != target)
    if state is not None:
        # Spending the remaining dodge early should cost as much at the
        # boundary as missing it. Keep the normal launch/release margins.
        change[:, 0] &= ~second_jump_choice(state)
    signed = logits * (2.*target.nan_to_num()-1.)
    # Include hard negatives: premature starts and releases must cost too.
    # Once on the correct side with a margin, ordinary likelihood takes over.
    penalty = (.55-signed).relu()
    return (penalty * known * torch.where(change, 1., .25)).sum(-1)


def evidence(post, credits, restart):
    """Small per-tick record, captured before the next GPU step reuses its buffers."""
    def paid(key):
        return credits[..., KEYS.index(key)] > 0
    touches = post.touched.bool()
    sole = touches & (touches.sum(-1, keepdim=True) == 1)
    attack = paid("shot") | paid("chance") | paid("pass") | paid("assist")
    overturned = (credits[..., KEYS.index("shot")] < 0) | (credits[..., KEYS.index("ownGoal")] < 0)
    return torch.stack((sole, attack, paid("save"), restart[:, None].expand_as(sole), overturned), -1)


def comparison(sides, goals, touches):
    """Competitive/sampled results only from matches with different policies."""
    mixed = sides[:, :1] != sides[:, 1:]
    return torch.stack([v.masked_fill(~(mixed & (sides == competitive)), 0).sum(dtype=torch.long)
                        for v in (goals, touches) for competitive in (True, False)])


LENGTH = 12  # 0.8 s of both main and midpoint controls, through the actual hit.


@torch.no_grad()
def select(rows, evidence, competitive):
    """Attribute delayed credit to its own touch. Never splice across resets."""
    marks = torch.stack(evidence).flatten(1, 2)
    sole, attack, save, reset, overturned = marks.unbind(-1)
    active, refined, terminal = (torch.stack([getattr(r, k) for r in rows])
                                 for k in ("active", "refined", "terminal"))
    tick = torch.arange(len(rows), device=marks.device)[:, None]
    kickoff = torch.stack([r.x[:, 13] for r in rows]) > .5
    # A score can end the last command early. No other missing command,
    # demolition, kickoff, goal or respawn may occur inside a lesson.
    cut = reset | terminal | ~active | ~refined | kickoff
    prior = torch.cat((torch.full_like(tick[:1].expand_as(cut[:1]), -1),
                       torch.where(cut, tick, -1).cummax(0).values[:-1]))
    hit = torch.where(sole & active & ~kickoff & (refined | reset), tick, -1).cummax(0).values
    # Save credit arrives five decisions after the block. Never teach a
    # subsequent tap in its place or a block from outside this rollout.
    blocked = tick-5
    save = save & (blocked >= 0) & (hit.gather(0, blocked.clamp_min(0).expand_as(hit)) == blocked)
    hit = torch.where(save, blocked, hit)
    # A shot that the same player then spoils is not a positive demonstration.
    # Only inspect the current play. A later kickoff cannot void a good goal.
    next_bad = torch.where(overturned, tick, len(rows)).flip(0).cummin(0).values.flip(0)
    next_end = torch.where(reset | terminal, tick, len(rows)).flip(0).cummin(0).values.flip(0)
    cancelled = (next_bad < len(rows)) & (next_bad <= next_end) & (next_bad <= tick+2*HZ)
    attack = attack & ~cancelled
    start = (hit-LENGTH+1).clamp_min(0)
    clean = (hit >= LENGTH-1) & (prior < start) & ~competitive[None] & active
    valid = clean & (tick-hit <= 15) & (attack | save)
    # One clip per car. Prioritize confirmed saves, and avoid replaying the
    # same touch twice if a later pass also earns assist credit.
    rank = torch.where(valid, tick+1+len(rows)*save.long(), 0)
    best, at = rank.max(0)
    seat = best.topk(min(24, len(best))).indices
    seat = seat[best[seat] > 0]
    stop = hit[at[seat], seat]
    return stop, seat


def button_mask(x, buttons, valid=None):
    """Controls supported by the physics in each contiguous [clip, slot] block."""
    ground = x[..., 11] > .5
    flip = x[..., -9] > .5
    if valid is None:
        valid = torch.ones_like(ground)
    prior = x[..., -12:-9]
    held = buttons == prior
    sustained = (buttons[:, :-1] == buttons[:, 1:]) & valid[:, 1:, None]
    stable = held | F.pad(sustained, (0, 0, 0, 1))
    # A short jump can have a measurable takeoff or spend the second
    # jump. Preserve that press and the release that made it possible.
    jump = buttons[..., 0] > .5
    launched = ground[:, :-1] & (x[:, 1:, 5] > 0.)
    spent = ~ground[:, :-1] & flip[:, :-1] & ~flip[:, 1:]
    changed = valid[:, 1:] & ~ground[:, 1:] & (launched | spent)
    impulse = jump & (prior[..., 0] < .5) & F.pad(changed, (0, 1))
    stable[..., 0] |= impulse | (~jump & F.pad(impulse[:, 1:], (0, 1)))
    # A dry boost request, a slide without wheel contact and an airborne
    # jump after the flip was spent cannot teach either action or inaction.
    available = torch.stack((ground | flip, x[..., 10] > 0, ground), -1)
    teach = stable & available & valid[..., None]
    # Do not train a spurious release immediately after an ignored tap.
    return teach & (held | F.pad(teach[:, :-1], (0, 0, 1, 0), value=True))


def rehearse(student, rows, marks, competitive):
    """One bounded supervised step after PPO. No sampled likelihood is reused."""
    stop, seat = select(rows, marks, competitive)
    if not len(seat):
        return dict(playClips=0, playCommands=0, replayedEdges=0, matchedEdges=0)
    # Gather only the selected seats. Don't concatenate all ~55k histories
    # a second time, or retain their underlying buffers between windows.
    turns = torch.arange(1-LENGTH, 1, device=seat.device)[None]+stop[:, None]
    def gather(key):
        small = torch.stack([getattr(r, key).index_select(0, seat) for r in rows])
        return small[turns, torch.arange(len(seat), device=seat.device)[:, None]]
    valid = gather("refined")
    mask = torch.stack((torch.ones_like(valid), valid), 2).flatten(1, 2)
    x = torch.stack((gather("x"), gather("mid")), 2).flatten(1, 2)
    y = torch.stack((gather("a"), gather("b")), 2).flatten(1, 2).clamp(-1., 1.)
    past = gather("past").repeat_interleave(2, 1)
    teach = button_mask(x, y[..., 5:], mask)
    # Flatten only after evaluating continuity within each individual clip.
    x, past, y, teach = x[mask], past[mask], y[mask], teach[mask]
    student.check_fit()
    raw, hidden = student.model(x, past)
    logits = _parameters(raw, torch.tanh)[2]+student.bias
    prior = x[:, -12:-9]
    target = y[:, 5:]
    edges = teach & (target != prior)
    match = edges & ((logits.detach() >= 0.) == target.bool())
    # Condition the controls on the buttons actually issued. Training a
    # different button combination's axis offsets would teach the wrong move.
    conditional = joint_raw(student.model, hidden, raw, target)
    axes = _parameters(conditional, torch.tanh)[0]
    motion = F.smooth_l1_loss(axes, y[:, :5], beta=.2, reduction="none")
    floor = x[:, 11] > .5
    air = ~floor | (target[:, 0].bool() & teach[:, 0])
    stick = motion[:, 0]+motion[:, 1]*floor+.4*motion[:, 2:].sum(1)*air
    buttons = F.binary_cross_entropy_with_logits(logits, target, reduction="none")*teach
    margin = transition_loss(raw, student.bias, prior, target.masked_fill(~teach, torch.nan), prior)
    loss = (stick+.35*buttons.sum(1)+margin).mean()
    # Keep isolated wins small compared with the normal replay updates.
    student.update(loss, 2.e-6*min(1., len(seat)/8.))
    return dict(playClips=len(seat), playCommands=len(x), replayedEdges=int(edges.sum()),
                matchedEdges=int(match.sum()))
