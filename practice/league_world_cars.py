"""Action-conditioned forecasts for individual teammates and opponents."""
import torch
from torch import nn
import torch.nn.functional as F

from league_design_cpu import ROLES
from league_ball_flight import car_displacement
from league_world_cars_cpu import LAYERS, OTHER, SCALE, SECONDS
from match_policy import BASE_WIDTH


RESPONSE_MIN = 100.  # Game units separating two actual endpoints in held-out scoring.


class Cars(nn.Module):
    """Shared motion predictor across the five visible slots, with a team flag."""

    def __init__(self):
        super().__init__()
        for key, dims in LAYERS.items():
            self.add_module(key, nn.Linear(*dims))
        # Begin close to coasting, keeping a small nonzero learning signal.
        with torch.no_grad():
            self.read.weight.mul_(.1)
            self.read.bias.zero_()
        for name, v in (("slots", OTHER.ravel()), ("roles", ROLES[1:]),
                        ("scale", SCALE), ("seconds", SECONDS)):
            self.register_buffer(name, torch.tensor(v), persistent=False)

    def forward(self, x, hidden, commands, *, training_target=False):
        car = x.index_select(1, self.slots).view(len(x), 5, 63)
        roles = self.roles[None, :, None].expand(len(x), -1, -1)
        pos = x[:, None, BASE_WIDTH+19:BASE_WIDTH+22]+car[..., 23:26]
        prefix = torch.cat((commands.nan_to_num(), commands.isfinite()), -1)
        scene = torch.cat((hidden, x[:, :21], x[:, 193:194], prefix.flatten(1)), 1)
        context = F.silu(self.scene(scene))[:, None].expand(-1, 5, -1)
        tokens = torch.cat((car, roles, pos, context), -1)
        h = F.silu(self.player(tokens))
        outputs = self.read(F.silu(self.mix(h))).view(len(x), 5, 3, 4)
        # Coasting must cover the nominal age of a cached midpoint pose too.
        elapsed = self.seconds[None]+x[:, 193:194]/30.
        base = car[..., None, 26:29]*(2300.*elapsed[:, None, :, None])
        delta = base+outputs[..., :3]*self.scale[:, None]
        if not training_target:
            delta = car_displacement(pos*5200., delta, torch)
        error = F.softplus(outputs[..., 3])*self.scale
        return delta, error, base


def objective(output, labels):
    """Each horizon learns both displacement and expected Euclidean error.

    The error target is detached so the model cannot improve calibration by
    deliberately worsening its own position forecast. Units are normalized
    per horizon to keep the two-second error from dominating shorter horizons.
    """
    predicted, error, _ = output
    valid = labels.isfinite().all(-1)
    scale = labels.new_tensor(SCALE)
    residual = (predicted-labels.nan_to_num())/scale[:, None]
    motion = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.25, reduction="none")
    miss = residual.detach().norm(dim=-1)
    loss = motion.mean(-1)+.25*(error/scale-miss).square()
    return loss.masked_fill(~valid, 0.).sum()/valid.sum().clamp_min(1)


@torch.no_grad()
def metrics(output, labels):
    """Sum held-out count, actual miss, estimated miss and coast miss by horizon."""
    predicted, error, base = output
    valid = labels.isfinite().all(-1)
    all_scores = torch.stack((valid, (predicted-labels).norm(dim=-1),
                              error, (base-labels).norm(dim=-1)), -1)
    return all_scores.masked_fill(~valid[..., None], 0.).sum((0, 1))


def _responses(predicted, labels, batch, copies, *, skip_driver=False):
    """Compare the same rival under two different commands from one reset.

    The first two other-car slots belong to allies. The remaining slots are
    matched to physical seats at the reset by league_world_data. No re-sorting
    by arrival time at the future frame, where those seats might have swapped.
    """
    n = len(batch.x)
    if (type(copies) is not int or copies < 2 or n % copies or
            labels.shape != (n, 5, 3, 3) or predicted.shape != labels.shape):
        raise ValueError("Expected complete groups of per-car forecasts")
    start = int(skip_driver)
    i, j = torch.triu_indices(copies-start, copies-start, offset=1, device=batch.x.device)+start
    groups = n//copies, copies
    same = []
    for value in (batch.x, batch.past):
        rows = value.flatten(1).unflatten(0, groups)
        same.append((rows == rows[:, :1]).all((1, 2)))
    commands = batch.actions.flatten(1).unflatten(0, groups)
    known = commands.isfinite().all(-1)
    different = ((commands[:, i]-commands[:, j]).abs() > 1e-5).any(-1)
    paired = (same[0] & same[1])[:, None] & known[:, i] & known[:, j] & different

    # A cut, demo or uncertain identity makes a label unavailable. Keep
    # valid pairs at the earlier horizons even when a later goal ends a play.
    truth = labels[:, 2:].unflatten(0, groups)
    valid = truth.isfinite().all(-1)
    mask = paired[..., None, None] & valid[:, i] & valid[:, j]
    actual = (truth[:, i]-truth[:, j]).masked_fill(~mask[..., None], 0.)
    guess = predicted[:, 2:].unflatten(0, groups)
    return guess[:, i]-guess[:, j], actual, mask


def response_loss(predicted, labels, batch, copies):
    """Teach the change in rival position induced by the focal player's inputs.

    Subtraction cancels the common starting pose and coasting motion. Include
    unchanged paths in training so ignoring an irrelevant move is learnable.
    """
    guess, actual, mask = _responses(predicted, labels, batch, copies)
    # Changes between alternatives are smaller than absolute position errors.
    scale = labels.new_tensor(SCALE)[:, None]/3.
    delta = F.smooth_l1_loss(guess/scale, actual/scale, beta=.25, reduction="none").mean(-1)
    return delta.masked_fill(~mask, 0.).sum()/mask.sum().clamp_min(1)


@torch.no_grad()
def response_metrics(predicted, labels, batch, copies, *, skip_driver=False):
    """Endpoint matching and errors on distinguishable held-out responses.

    A positive dot product means pairing the two forecasts with their own
    observations costs less squared error than swapping them. A forecast
    independent of the chosen command earns half credit and zero improvement.
    """
    guess, actual, mask = _responses(predicted, labels, batch, copies, skip_driver=skip_driver)
    base = actual.norm(dim=-1)
    mask &= base >= RESPONSE_MIN
    correct = ((guess*actual).sum(-1).sign()+1.)*.5
    errors = (guess-actual).norm(dim=-1)
    scores = torch.stack((mask, correct, errors, base), -1)
    return scores.masked_fill(~mask[..., None], 0.).sum((0, 1, 2))
