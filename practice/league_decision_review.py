"""Replay one real decision eight ways on training-only GPU handovers.

An airborne pose alone loses jump availability, wheel contact and momentum.
Run the whole lead-up again with the issued commands of *all* cars. Only
the focal car changes its next input. Every driver then reacts to the play.
"""
import torch
import torch.nn.functional as F

from gpu_match import HZ
from league_branches import COPIES as PATHS
from league_contact import TOUCH_SCALE
from league_design_lessons import joint_raw
from league_execution import second_jump_choice
from league_rewards import KEYS
from league_skill_practice import _ball, _first
from match_freedom import _parameters


COPIES, MAX_GROUPS = 8, 8
LEAD, AFTER = HZ, 2*HZ
BURST = 6  # 200 ms on the ground. A second press needs only one command.


def choose(rows, cars, seed):
    """Find a common half-step with real second-jump choices and ground races."""
    state = torch.stack([x for row in rows[:LEAD] for x in (row.x, row.mid)])
    x = state.flatten(0, 1)
    available = torch.stack([r.active & r.refined & ~r.terminal for r in rows[:LEAD]])
    # No goal, respawn or touch before branching in this arena. Exclude
    # contacts from the first four physics ticks of a midpoint decision.
    clean = available.repeat_interleave(2, 0) & (state[..., 14] == 0)
    clean = clean.unflatten(1, (-1, cars)).all(-1).long().cummin(0).values.bool()
    near = (x[:, 15:18]*x.new_tensor([8200., 10400., 2050.])).norm(dim=-1)
    race = (near < 3200.) & (near > 260.) & (x[:, 21] < .85) & (x[:, 13] == 0)
    air = second_jump_choice(x) & (x[:, 2]*2050. > 40.)
    ground = (x[:, 11] > .5) & (x[:, -12] == 0.) & (x[:, 2]*2050. < 50.)
    act = torch.stack([a for row in rows[:LEAD] for a in (row.a, row.b)]).flatten(0, 1)
    # Prefer actual second presses while still allowing comparisons with a
    # preserved dodge. Rank by proximity, never by the eventual score.
    rank = (1.+(3200.-near)/3200.+air*3.+air*act[:, 5])
    rank = torch.where(race & (air | ground), rank, 0.).view(len(state), -1, cars)
    scores, actors = rank.max(-1)
    scores = scores*clean
    # Keep at most one branch point per unique replay origin. The original
    # handover has four already diverging copies of each of those starts.
    scores, lane = scores.unflatten(-1, (-1, PATHS)).max(-1)
    values, origins = scores.topk(min(MAX_GROUPS, scores.shape[1]))
    # Rotate tie breaking for equal lineups without consuming policy RNG.
    merit = values.sum(-1)
    slot = int(merit.roll(seed % len(state)).argmax()-seed) % len(state)
    origins = origins[slot, values[slot] > 0]
    fields = origins*PATHS+lane[slot, origins]
    seats = actors[slot, fields]
    return slot, fields, seats, air.view_as(rank)[slot, fields, seats]


def alternatives(x, direct, observed, air):
    """Branch 0 is unmodified. Branch 1 retries the actual sampled command."""
    commands = direct[:, None].repeat(1, COPIES, 1)
    # Retry only the studied inputs. A different boost request should
    # never be evidence for the direction of a jump.
    commands[:, 1, 5] = observed[:, 5]
    commands[:, 1, 2:5] = torch.where(observed[:, 5:6] > .5, observed[:, 2:5].clamp(-1., 1.),
                                       direct[:, 2:5])
    commands[:, 2, 5] = 0.
    commands[:, 3:, 5] = 1.
    commands[:, 3:, 2:5] = commands.new_tensor(
        [[0., 0., 0.], [-1., 0., 0.], [-.7071, -.7071, 0.], [-.7071, .7071, 0.], [1., 0., 0.]])
    drive = direct[:, None].repeat(1, COPIES, 1)
    drive[:, 1, :2] = observed[:, :2].clamp(-1., 1.)
    drive[:, 1, 6:] = observed[:, 6:]
    drive[:, 1, 5] = 0.
    drive[:, 2:, 5:] = 0.
    drive[:, 2:, 0] = drive.new_tensor([1., 1., 0., -1., 1., 1.])
    drive[:, 3, 6] = drive[:, 6, 6] = (x[:, 10] > 0.).float()
    # Straighten or tighten a turn. Preserve the other inputs, including
    # analog air orientation. This is a trial, never a live steering rule.
    drive[:, 6, 1] *= .35
    drive[:, 7, 1] = (1.6*drive[:, 7, 1]).clamp(-1., 1.)
    drive[:, 7, 7] = 1.
    return torch.where(air[:, None, None], commands, drive)


def grade(x, end, mine, other, credits, valid, scores):
    """Evidence of first, productive contact. No payoff for speed in isolation."""
    tick = torch.arange(len(x), device=x.device)[:, None]
    hit = _first(mine)
    first = tick == hit
    after = tick >= hit
    goal = scores.sum(0)
    clean = (hit < _first(other)) & (valid | (scores != 0).cumsum(0).bool()).all(0)
    # Do not attribute a later teammate's goal or an opponent's clear to
    # the approach. Inspect ball travel until the next touch or reset.
    ball = _ball(torch.cat((x, end[None])))
    origin = (first*ball[1:, :, 1]).sum(0)
    travel = ball[1:, :, 1]-origin
    solo = ((other | (mine & ~first)) & after).cumsum(0) == 0
    window = valid & after & solo & (tick < hit+HZ) & (scores == 0)
    def event(key):
        return credits[..., KEYS.index(key)]
    possession = event("possession")
    shot = event("shot")
    spoiled = (shot < 0) | (event("ownGoal") < 0) | ((possession < 0) & (tick < hit+HZ))
    safe = (goal > 0) | ((goal == 0) & (end[:, 27] < .5))
    safe &= ~(valid & after & spoiled).any(0)
    save = ((event("save") > 0) & valid & after).any(0)
    attack = ((shot > 0) | (event("pass") > 0) | (event("chance") > 0))
    useful = (after & valid & attack).any(0) | save
    improved = (first & (event("touch") > .005*TOUCH_SCALE)).any(0)
    useful |= (window & ((possession > 0.) | ((travel >= 220.) & improved))).any(0)
    useful |= (valid & after & solo & (scores > 0)).any(0)
    # A quicker arrival can break a tie only between equally good outcomes.
    # Preserve goals and saves even if a slower branch produced them.
    good = clean & safe & useful
    value = 5.*goal+2.*(save & safe)+good*(1.+.5*(attack & valid & after).any(0)
                                          +.25*(1.-hit/len(x)))
    return good, value, hit


def winners(good, value):
    """No lesson on a tie, or when the competitive driver already did better."""
    allowed = value.masked_fill(~good, -torch.inf)
    best, pick = allowed.max(-1)
    # Equivalent to at least three 15 Hz ticks in a two-second comparison.
    return pick, (pick > 0) & (best > value[:, 0]+.02)


@torch.no_grad()
def compare(sim, student, probe, source, seed):
    if getattr(probe, "held_out", None) is not False:
        raise ValueError("Only training starts can supply driving lessons")
    (state, clock), info = probe.prepared
    cars = 2*info.mode
    slot, fields, seats, air = choose(source, cars, seed)
    if not len(fields):
        return None
    device = state.device
    ids = fields.repeat_interleave(COPIES)
    group = torch.arange(len(fields), device=device)
    arena = torch.arange(len(ids), device=device)
    actor = seats.repeat_interleave(COPIES)
    focus = (arena*cars+actor).view(-1, COPIES)
    original = fields*cars+seats
    prior, previous = probe.seats()
    prior = prior.unflatten(0, (-1, cars))[ids].flatten(0, 1)
    commands = [a for r in source[:LEAD+1] for a in (r.a, r.b)]
    start = slot//2
    expected = (source[start].mid if slot % 2 else source[start].x)[original]
    at = -1
    target = same = burst = None
    executed = []

    def drive(x, history):
        nonlocal at, target, same, burst
        at += 1
        if at < slot:
            return commands[at].view(-1, cars, 8)[ids].flatten(0, 1)
        raw, _ = student.model(x, history)
        mean, _, switch = _parameters(raw, torch.tanh)
        action = torch.cat((mean.clamp(-1., 1.), (switch+student.bias >= 0.).float()), 1)
        if at == slot:
            reference = (source[start].mid if slot % 2 else source[start].x).view(-1, cars, x.shape[-1])
            delta = x.view(len(ids), cars, -1)-reference[ids]
            same = delta.view(len(fields), -1).abs().amax(-1) < 1.e-4
            target = alternatives(expected, action[focus[:, 0]], commands[slot][original], air)
            action[focus] = target
            burst = (~air[:, None]).expand_as(focus)
            executed.append(torch.ones_like(burst))
        elif at < slot+BURST:
            # Let all air trials react immediately. End the short ground
            # intervention at contact, takeoff or a change of surface.
            burst = burst & (x[focus, 11] > .5) & (x[focus, 14] == 0.) & (x[focus, 2]*2050. < 50.)
            action[focus[:, 2:]] = torch.where(burst[:, 2:, None], target[:, 2:], action[focus[:, 2:]])
            executed.append(burst)
        return action

    goals, rewards, path = [], [], dict(checkDodgeAt=start)
    played, _ = sim.play({"large": student}, info.mode, (state[ids], clock[ids]), seed,
                          start+AFTER, prior=prior, previous=previous[ids], review=drive,
                          scores=goals, credits=rewards, trajectory=path)
    rows = played[start:]
    flat = focus.flatten()
    def gather(name):
        return torch.stack([getattr(r, name)[flat] for r in rows])
    x = gather("x")
    terminal, live = gather("terminal"), gather("active")
    valid = live & ((terminal | ~live).long().cumsum(0) == terminal.long())
    touches = path["touches"][start:]
    mine = touches[:, arena, actor] & (touches.sum(-1) == 1) & valid
    other = touches.any(-1) & ~mine
    scores = torch.stack(goals[start:])*(1-2*(actor//info.mode))
    scores *= (scores != 0).cumsum(0) == 1
    good, value, hit = grade(x, path["end"][flat], mine, other,
                             torch.stack(rewards[start:])[:, arena, actor], valid, scores)
    good &= ~(terminal & live & (scores == 0)).any(0)
    pick, better = winners(good.view_as(focus), value.view_as(focus))
    # A midpoint command that was discarded cannot be evidence. Require
    # real consumption of an attempted second jump before teaching it.
    selected = focus[group, pick]
    command = target[group, pick]
    changed = (command-target[:, 0]).abs().amax(-1) > 1.e-4
    after = rows[1].x if slot % 2 else rows[0].mid
    spent = (after[selected, -9] < .5) & (after[selected, 11] < .5)
    dodged = path["anyDodge" if slot % 2 else "firstDodge"][group*COPIES+pick, seats]
    consistent = dodged == (command[:, 2:5].abs().sum(-1) >= .5)
    keep = same & better & (~air | (changed & ((command[:, 5] == 0) | (spent & consistent))))
    if slot % 2:
        keep &= rows[0].refined[selected]
    stats = dict(reviewAir=int((same & air).sum()), reviewGround=int((same & ~air).sum()),
                 reviewDiverged=int((~same).sum()), learnedAir=int((keep & air).sum()),
                 learnedGround=int((keep & ~air).sum()))
    # Fit only the actual intervention. Never teach sampled future commands,
    # an unexecuted midpoint, or an approach after a hit or takeoff.
    duration = torch.where(air | (pick == 1), 1, BURST)
    limit = hit.view_as(focus)[group, pick]
    examples = []
    for k in range(BURST):
        t, mid = divmod(k+slot%2, 2)
        row = rows[t]
        point = (row.mid if mid else row.x)[selected]
        issued = (row.b if mid else row.a)[selected]
        use = keep & (duration > k) & (limit >= t) & (point[:, 14] == 0.)
        use &= executed[k][group, pick]
        if mid:
            use &= row.refined[selected]
        examples.append((point, row.past[selected], issued, use, air))
    obs, history, actions, mask, airborne = (torch.stack(v) for v in zip(*examples, strict=True))
    weights = mask/mask.sum(0).clamp_min(1)
    return stats, obs[mask], history[mask], actions[mask], airborne[mask], weights[mask]


def teach(student, batch):
    if batch is None:
        return {}
    stats, x, history, target, air, weights = batch
    stats.update(reviewCommands=len(x), reviewSteps=0)
    if not len(x):
        return stats
    student.check_fit()
    raw, hidden = student.model(x, history)
    conditioned = joint_raw(student.model, hidden, raw, target[:, 5:])
    axes, _, logits = _parameters(conditioned, torch.tanh)
    motion = F.smooth_l1_loss(axes, target[:, :5], beta=.2, reduction="none")
    buttons = F.binary_cross_entropy_with_logits(logits+student.bias, target[:, 5:], reduction="none")
    # A wait teaches no air-stick preference. Never train a dry boost
    # request, an airborne slide or arbitrary ground pitch from these trials.
    jump = buttons[:, 0]+(target[:, 5] > .5)*motion[:, 2:].sum(1)
    drive = motion[:, :2].sum(1)+buttons[:, 2]+buttons[:, 1]*(x[:, 10] > 0.)
    loss = torch.where(air, jump, drive+.5*jump)
    # Balance per decision, not by burst length. Bound influence of a
    # single sparse result relative to ordinary replay and PPO updates.
    count = stats["learnedAir"]+stats["learnedGround"]
    student.update((loss*weights).sum()/max(1, count), 1.5e-6*min(1., count/4.))
    stats["reviewSteps"] = 1
    return stats
