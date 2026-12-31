"""Action-conditioned forecasts for individual teammates and opponents."""
import torch
from torch import nn
import torch.nn.functional as F

from league_design_cpu import ROLES
from league_world_cars_cpu import LAYERS, OTHER, SCALE, SECONDS
from match_policy import BASE_WIDTH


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

    def forward(self, x, hidden, commands):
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
