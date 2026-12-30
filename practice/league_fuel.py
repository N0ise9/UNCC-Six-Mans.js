"""Open-play boost telemetry. The policy sees neither counts nor outcomes."""
import torch

from match_policy import BASE_WIDTH


DEMO = BASE_WIDTH + 19 + 17  # own car's demolition flag before the first command
KEYS = ("decisions", "empty", "low", "burns", "capped", "cappedBurns", "pickups",
        "dryPickups", "dryFollowed", "dryBurned", "commands", "requests", "dryCommands", "dryRequests")


@torch.no_grad()
def usage(batch):
    """Count 15 Hz car decisions and 30 Hz executed commands separately.

    Low includes empty up to (but excluding) one small pad. A dry pickup
    starts the decision empty. Its follow-up must be available for both
    positive and negative cases, including spending on the pickup itself.
    """
    x = batch.x
    active = (batch.learner & batch.alive & ~batch.terminal
              & ~x[..., 13].bool() & ~x[..., DEMO].bool())
    empty = active & (x[..., 10] == 0.)
    low = active & (x[..., 10] < .12)
    capped = (active & x[..., 11].bool() & (x[..., 2]*2050. <= 80.)
              & (x[..., 3:5].square().sum(-1) >= (2290./2300.)**2))
    # Native consumption covers both commands and any minimum boost time.
    # A press on an empty tank alone cannot set it.
    burn = active & batch.burn
    pickup = active & (batch.pickup > 0.)
    dry = pickup & empty
    # Do not follow a refill across a cut, a different driver or a respawn.
    continuous = (batch.boost_end[:-1] - 100.*x[1:, :, 10]).abs() < .001
    followed = dry[:-1] & active[1:] & continuous
    spent = followed & (burn[:-1] | burn[1:])

    # A timed sequence holds one command across both halves. Check the
    # actual tank on each half, even when the selector skipped a new draw.
    first = active & (batch.executed[..., 6] > .5)
    second = active & (batch.mid_executed[..., 6] > .5)
    dry_mid = active & (batch.mid_x[..., 10] == 0.)
    decisions, start_empty = active.sum(), empty.sum()
    totals = torch.stack((
        decisions, start_empty, low.sum(), burn.sum(), capped.sum(), (capped & burn).sum(),
        pickup.sum(), dry.sum(), followed.sum(), spent.sum(), 2*decisions,
        first.sum()+second.sum(), start_empty+dry_mid.sum(), (first & empty).sum()+(second & dry_mid).sum(),
    ))
    return dict(zip(KEYS, totals.tolist(), strict=True))
