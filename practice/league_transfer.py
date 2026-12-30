"""Button choices at identical observations, before the practice policy changes.

These counts measure a gap between exploratory commands and deterministic
inference. They do not predict match outcomes. A second decision sees the
actual first command and its consequences, even when the first choice differs.
"""
import torch

from match_policy import BASE_WIDTH


KEYS = ("commands", "sampledJump", "directJump", "jumpAgreement",
        "sampledBoost", "directBoost", "boostAgreement",
        "sampledSlide", "directSlide", "slideAgreement",
        "opportunities", "sampledLaunch", "directLaunch", "launchAgreement")


def _counts(actor, x, executed, active):
    # Use the deployment threshold and driver bias, without exploration or
    # another random draw. Restrict this comparison to buttons. Ground trials
    # can change the analog axes after sampling.
    direct = actor.actions(x)[..., 5:] > .5
    sampled = executed[..., 5:] > .5

    def compare(mask, i):
        a, b = sampled[..., i], direct[..., i]
        return mask & a, mask & b, mask & (a == b)

    # Of the three jump exploration contexts, only a launch from the
    # ground has wheels down and the previous button up. This is a count
    # of eligible inputs, not distinct plays, successful jumps or hits.
    jump = actor._jump_temperature(x)
    launch = (active & (x[..., 11] > .5) & (x[..., -12] <= .5)
              & (jump > 0. if jump is not None else False))
    rows = (active, *compare(active, 0), *compare(active, 1), *compare(active, 2),
            launch, *compare(launch, 0))
    return torch.stack(rows, -1).sum((0, 1), dtype=torch.int32)


@torch.no_grad()
def measure(actor, batch):
    """Aggregate one mode's full rollout with one small transfer to the host."""
    raw = (batch.learner & batch.policy & batch.alive & ~batch.terminal
           & ~batch.x[..., 13].bool() & ~batch.x[..., BASE_WIDTH+19+17].bool())
    tally = _counts(actor, batch.x, batch.executed, raw)
    # A command repeated across both halves is only one decision. An
    # independent draw at the midpoint is counted even when it agrees.
    tally += _counts(actor, batch.mid_x, batch.mid_executed, raw & batch.mid_active)
    return dict(zip(KEYS, tally.tolist(), strict=True))
