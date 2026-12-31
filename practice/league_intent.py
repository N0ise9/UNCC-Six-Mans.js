"""Training-only forecasts of measured commands and subsequent play.

Each command horizon contains three onsets, then three releases in jump,
boost, handbrake order. Only the change possible from the starting state is
scored. Each tactical horizon has the nine observations listed in EVENTS.
These describe what the player actually did. None are inputs to the actor.
"""
import torch
from torch.nn import functional as F

from league_play_targets import impacts
from league_reconstruction import _links


HORIZONS = (.1, .25, .5, 1., 3.)
TACTICAL = (2., 5.)
EVENTS = ("aerialTouch", "aerialCarry", "groundCarry", "grounded", "contest",
          "support", "advance", "rivalAdvance", "recover")
COMMANDS = 6*len(HORIZONS)
WIDTH = COMMANDS + len(TACTICAL)*len(EVENTS)


def _windows(rows):
    # Integer tenths of a millisecond avoid drift across a long recording.
    # Insert a gap longer than any forecast at every cut, even if the next
    # segment returns to the same score, timestamp or kickoff state.
    stamp = (rows[:, 0]*10000.).round().long()
    elapsed = torch.where(_links(rows).squeeze(-1), stamp.diff(), 60000)
    clock = torch.cat((stamp.new_zeros(1), elapsed.cumsum(0)))
    wanted = torch.stack([clock+round(t*10000) for t in HORIZONS+TACTICAL], 1)
    after = torch.searchsorted(clock, wanted).clamp_max(len(rows)-1)
    late = clock[after]-wanted
    # Demand coverage through the deadline, but count only events on or
    # before it. An input 10 ms late cannot settle an earlier prediction.
    end = after-(late > 0).long()
    valid = (late >= 0) & (late <= 551)
    # A carry needs at least 250 ms of evidence *after* its first hit.
    # Truncate eligible start times so the proof stays inside each window.
    cutoff = torch.searchsorted(clock, clock[end[:, -2:]]-2500, right=True)-1
    return end, valid, after[:, 1], cutoff.clamp_min(0)


def _counts(events, end):
    """Count (current, end] separately for each car and event type."""
    total = events.cumsum(0, dtype=torch.int32)
    return total[end]-total[:, None]


def _commands(actions, end, valid):
    buttons = actions[..., 5:]
    down, up = buttons == 1., buttons == 0.
    hits = _counts(torch.cat((down, up), -1), end)
    span = end-torch.arange(len(actions), device=actions.device)[:, None]
    complete = (hits[..., :3]+hits[..., 3:]) == span[..., None, None]
    possible = torch.cat((up, down), -1)[:, None]
    # A later opposite state proves a transition even across an unrecorded
    # button sample. Missing states cannot prove a negative or an initial state.
    changed = hits > 0
    known = possible & valid[..., None, None] & (changed | torch.cat((complete, complete), -1))
    return changed.float().masked_fill_(~known, torch.nan)


def simulated_commands(actions, hz):
    """Match replay onset/release labels on one contiguous simulation clip."""
    # For a deadline between two commands we need coverage through the
    # later packet, but the packet itself is outside the prediction window.
    at = torch.arange(len(actions), device=actions.device)[:, None]
    spans = actions.new_tensor(HORIZONS)*hz
    end = (at+spans.floor().long()).clamp_max(len(actions)-1)
    valid = at+spans.ceil().long() < len(actions)
    buttons = _commands(actions[:, None], end, valid)
    return buttons.flatten(1)


def _tactics(rows, cars, end, valid, proof, cutoff):
    n, c = cars.shape[:2]
    ball, velocity = rows[:, None, 7:10], rows[:, None, 10:13]
    pos, vel = cars[..., :3], cars[..., 3:6]
    delta = ball-pos
    gap = delta.norm(dim=-1)
    hit, possible = impacts(rows, gap)
    side = torch.arange(c, device=cars.device) < c//2
    d = 2.*side.float()-1.

    def team(event, rival=False):
        seen = event.reshape(n, 2, c//2).any(-1)
        return (seen.flip(-1) if rival else seen).repeat_interleave(c//2, -1)

    z = pos[..., 2]
    q = cars[..., 6:10]
    upright = (1.-2.*q[..., :2].square().sum(-1)) > .7
    floor = (z >= 10.) & (z <= 35.) & (vel[..., 2].abs() < 150.) & upright
    airborne = ((z >= 150.) & (z < 1850.) & (pos[..., 0].abs() < 3800.)
                & (pos[..., 1].abs() < 4800.) & (pos[..., :2].abs().sum(-1) < 7450.))
    upfield = velocity[..., 1]*d
    advance = hit & (upfield > 350.) & (upfield-upfield.roll(1, 0) > 200.)
    depth = delta[..., 1]*d
    support = (team(advance) & ~hit & floor & (depth > 300.) & (gap > 750.)
               & (gap < 3000.) & (vel[..., 1]*d > -350.))

    # Proximity alone doesn't establish a challenge. Require a ball impulse
    # between opposing cars both driving toward contact just before impact.
    approach = (delta*vel).sum(-1)/gap.clamp_min(1.)
    converging = (gap < 275.) & (approach.roll(1, 0) > 250.)
    contest = possible[:, None] & converging & team(converging, rival=True)

    # A lone touch aloft and a sustained carry are different lessons. Start
    # only on an attributable impulse, then verify proximity, matched motion
    # and real progress without another car taking the ball away.
    near = ((delta[..., 2] > 30.) & (gap < 325.) & ((velocity-vel).norm(dim=-1) < 700.)
            & (upfield > 100.) & (vel[..., 1]*d > 100.) & (~possible[:, None] | hit))
    stable = torch.stack((near & airborne, near & floor & (ball[..., 2] >= 122.)
                          & (delta[..., :2].norm(dim=-1) < 115.)), -1)
    breaks = (~stable).cumsum(0, dtype=torch.int32)
    travel = (ball[proof, :, 1]-ball[..., 1])*d
    carry = (stable & (breaks[proof] == breaks) & (hit & (travel >= 75.))[..., None])
    carried = _counts(carry, cutoff) > 0

    # Ambiguous impacts cannot prove a specific player failed to touch the
    # ball. Keep independently observed contests and off-ball movement.
    ambiguous = (possible & ~hit.any(-1))[:, None] & (gap < 325.)
    events = torch.stack((hit & airborne, ~floor, contest, support, advance,
                          team(advance, rival=True), ambiguous, team(ambiguous),
                          team(ambiguous, rival=True)), -1)
    high, lifted, duel, cover, sent, rival, uncertain, ally_unknown, rival_unknown = (
        _counts(events, end) > 0).unbind(-1)
    recovered = (depth[end] > 300.) & ((pos[:, None, :, 1]-pos[end, :, 1])*d > 600.)
    result = torch.stack((high, *carried.unbind(-1), ~lifted, duel, cover, sent, rival, recovered), -1)
    # Missing reconstructed inputs are normal and do not invalidate measured
    # motion. Missing physics could hide either participant or a ball impulse.
    known = rows[:, 7:13].isfinite().all(-1) & cars[..., :10].isfinite().all((1, 2))
    valid = valid & known[:, None] & (_counts(~known, end) == 0)
    mask = valid[..., None, None].expand_as(result).clone()
    mask[..., :3] &= result[..., :3] | ~uncertain[..., None]
    mask[..., 5] &= (c > 2) & (cover | ~ally_unknown)
    mask[..., 6] &= sent | ~uncertain
    mask[..., 7] &= rival | ~rival_unknown
    mask[..., 8] &= depth[:, None] < -150.
    return result.float().masked_fill_(~mask, torch.nan)


@torch.no_grad()
def targets(rows, actions):
    """Unshuffled native rows and aligned command labels in recorded seat order."""
    if (rows.ndim != 2 or rows.shape[1] not in (58, 100, 142) or rows.device != actions.device
            or actions.shape != (len(rows), (rows.shape[1]-16)//21, 8)):
        raise ValueError("Expected native Soccar rows with aligned eight-channel controls")
    n, c = actions.shape[:2]
    if n < 2:
        return rows.new_full((n, c, WIDTH), torch.nan)
    end, valid, proof, cutoff = _windows(rows)
    buttons = _commands(actions, end[:, :-2], valid[:, :-2])
    cars = rows[:, 16:].reshape(n, c, 21)
    world = _tactics(rows, cars, end[:, -2:], valid[:, -2:], proof, cutoff)
    return torch.cat((buttons.transpose(1, 2).flatten(2), world.transpose(1, 2).flatten(2)), -1)


def _check(logits, labels):
    if logits.ndim != 2 or logits.shape != labels.shape or logits.shape[1] != WIDTH:
        raise ValueError("Expected aligned intent logits and labels")


def objective(logits, labels):
    """Masked binary log loss per decision. Missing labels contribute no gradient."""
    _check(logits, labels)
    valid = labels.isfinite()
    loss = F.binary_cross_entropy_with_logits(logits.masked_fill(~valid, 0.),
                                               labels.masked_fill(~valid, 0.), reduction="none")
    return (loss*valid).sum(1)/valid.sum(1).clamp_min(1)


@torch.no_grad()
def metrics(logits, labels):
    """Per horizon: exposed idle jump/boost inputs, summed Brier error, onsets."""
    _check(logits, labels)
    predicted, truth = (v[:, :COMMANDS].reshape(len(v), len(HORIZONS), 6)[..., :2].float()
                        for v in (logits, labels))
    known = truth.isfinite()
    error = (predicted.sigmoid()-truth).square().masked_fill_(~known, 0.)
    return torch.stack((known.sum((0, 2)), error.sum((0, 2)), (truth == 1.).sum((0, 2))), 1)
