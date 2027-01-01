"""Airborne second presses, evaluated on the command the game receives."""
from math import cos, radians

import torch

from league_execution import second_jump_choice
from league_fuel import DEMO


FIELDS = ("opportunities", "waits", "presses", "predicted", "timed", "falsePress",
          "falseBack", "known", "matched", "wrong", "missed", "directional", "neutral",
          "matchedDirectional", "matchedNeutral", "wrongBack")


def _heading(axes):
    pitch, yaw, roll = axes.unbind(-1)
    return torch.stack((-pitch, yaw+roll), -1)


def _labels(x, prior, y):
    # Require agreement between the preceding aligned target and what the
    # actor really saw. A hold, kickoff, respawn or absent flag is no choice.
    ready = (second_jump_choice(x) & (x[:, 13] == 0.) & (x[:, DEMO] < .5)
             & (prior == 0.))
    wait, press = ready & (y[:, 5] == 0.), ready & (y[:, 5] == 1.)
    axes = y[:, 2:5]
    # Only a measured impulse supplies either an exact centered command or
    # the canonical unit direction. Never turn a missing axis into a zero.
    neutral = press & (axes == 0.).all(-1)
    target = _heading(axes)
    dodge = press & (axes[:, 2] == 0.) & ((target.square().sum(-1)-1.).abs() < .001)
    return wait, press, neutral, dodge, target.nan_to_num()


def objective(x, prior, y, jump_logit, axes):
    """Score when to spend the jump and what that press should accomplish.

    The timing term weights waits and starts equally per *decision*, leaving
    their observed frequency intact. The heading term is conditional on a
    demonstrated press. A wait never imposes a stick target in free flight.
    """
    wait, press, neutral, dodge, target = _labels(x, prior, y)
    timing = (.35-torch.where(press, jump_logit, -jump_logit)).relu()
    timing = (timing*(wait | press)).sum()/(wait | press).sum().clamp_min(32)
    # Evaluate the controller's actual clipped values. Keep the gradient
    # through saturated means so a strong wrong-way command can reverse.
    axes = axes + (axes.clamp(-1., 1.)-axes).detach()
    command = _heading(axes)
    along = (command*target).sum(-1)
    # A projection margin also gives a useful gradient for exactly opposite
    # or centered predictions, where a cosine loss alone can stall.
    angle = 1.-along/command.norm(dim=-1).clamp_min(.25)
    impulse = angle + (.6-along).relu()
    centered = (axes.abs().sum(-1)-.3).relu()
    # Taper sparse batches and empty graph captures. A rare measured impulse
    # cannot dictate an update by itself.
    maneuver = (dodge*impulse + neutral*centered).sum()/(dodge | neutral).sum().clamp_min(8)
    return .035*timing + .08*maneuver, dodge | neutral


def counts(x, prior, y, jump, axes):
    """Exact-packet joint accuracy on autonomous buttons and stick outputs.

    Match directional dodges within 30 degrees. A stall after yaw/roll
    cancellation is neither a centered double jump nor a directional hit.
    Unresolved presses contribute only to timing, never to direction scores.
    """
    wait, press, neutral, dodge, target = _labels(x, prior, y)
    known, ready = neutral | dodge, wait | press
    axes = axes.clamp(-1., 1.)
    vector = _heading(axes)
    flip = axes.abs().sum(-1) >= .5
    moves = flip & (vector.abs().amax(-1) >= .1)
    backward = moves & (-vector[:, 0] > vector[:, 1].abs())
    close = (vector*target).sum(-1) >= cos(radians(30))*vector.norm(dim=-1)
    heading = jump & dodge & moves & close
    centered = jump & neutral & ~flip
    hit = heading | centered
    wrong = known & jump & ~hit
    return torch.stack((ready, wait, press, ready & jump, press & jump, wait & jump,
                        wait & jump & backward, known, hit, wrong, known & ~jump,
                        dodge, neutral, heading, centered, wrong & backward), -1).sum(0)
