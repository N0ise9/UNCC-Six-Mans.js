"""Batched launches and retained movements. Competitive practice samples the
selector and corrections. Standalone self-play keeps deterministic proposals.
"""
import torch
from torch.nn.functional import linear

from match_controls import _moves
from match_freedom import _parameters
from match_moves import SPAWNS, STATE, STEPS, Strategy
from match_retention import LENGTH, Retention


def freeze(movement):
    """Strip training history and Adam moments before saving the library."""
    if movement is None:
        return None
    if movement["version"] != 1:
        raise ValueError("Unsupported movement checkpoint")
    memory = Retention(movement["memory"])
    planner = Strategy("cpu", movement["strategy"])
    moves = planner.export(movement["launches"].cpu().numpy(), memory)
    return [torch.from_numpy(a.copy()) for a in moves.arrays()]


def restore(arrays):
    return _moves(tuple(t.detach().cpu().numpy().copy() for t in arrays))


def approach(x):
    """match_retention._approach for all cars, in car-relative coordinates."""
    (px, py, pz, vx, vy, vz, c, s, pitch, roll, boost, ground, flip, _, touch,
     bx, by, bz, dx, dy, dz, eta, ix, iy, iz, race, rank, danger) = x[..., :28].unbind(-1)
    c = torch.where((c == 0) & (s == 0), 1., c)
    bx, by, bz = bx*8200., by*10400., bz*2050.
    vx, vy = vx*2300., vy*2300.
    dx, dy = dx*6000., dy*6000.
    gap = torch.hypot(bx, by)
    along, across = (c*bx+s*by)/(130+gap), (c*by-s*bx)/(130+gap)
    forward, lateral = c*vx+s*vy, c*vy-s*vx
    ix, iy = (ix-px)*4100., (iy-py)*5200.
    reach = 180.+torch.hypot(ix, iy)
    rivals = x[..., 58:97].unflatten(-1, (3, 13))
    rx = rivals[..., 1]*8200.
    ry = rivals[..., 2]*10400.
    rz = 2050.*(rivals[..., 3]-pz[..., None])
    xx = rx+.25*(2300.*rivals[..., 4]-vx[..., None])
    yy = ry+.25*(2300.*rivals[..., 5]-vy[..., None])
    closer = xx.square()+yy.square() < rx.square()+ry.square()
    rx, ry = torch.where(closer, xx, rx), torch.where(closer, yy, ry)
    dist = (rx.square()+ry.square()+rz.square()).sqrt()
    valid = (rivals[..., 0] > 0) & (rivals[..., 11] == 0)
    best, which = dist.masked_fill(~valid, 1550.).min(-1)
    threat = (1.-best/1550.).relu()
    rx = rx.gather(-1, which[..., None]).squeeze(-1)
    ry = ry.gather(-1, which[..., None]).squeeze(-1)
    ahead, side = threat*(c*rx+s*ry)/(best+100.), threat*(c*ry-s*rx)/(best+100.)
    return torch.stack((2*ground, 2*flip, 2*danger, 4*rank, 2*touch, pz*6,
        pitch*2.4, roll*2., vz*2., forward/900., lateral/700., .75*c, .75*s,
        .45*boost, .6*(boost < .05), torch.log1p(gap/220.), along*1.5, across*2.,
        .38*py, .3*px, bz/420., (c*dx+s*dy)/1850., (c*dy-s*dx)/1550., dz*4.,
        (c*ix+s*iy)/reach, (c*iy-s*ix)/reach*1.6, iz*3., eta*1.5, race*1.2,
        threat*1.5, ahead*1.4, side*1.6, 2.*px.sign()*(px.abs() > .91),
        2.*py.sign()*(py.abs() > .91)), -1)


class Library:
    """One state machine per car, fixed dimensions for CUDA graph replay."""
    def __init__(self, tensors, fields):
        restore(tensors)  # Check dimensions, finite values and control ranges.
        self.launches, starts, self.actions, *self.network = [a.to(fields.device) for a in tensors]
        self.spawns = self.launches.new_tensor(SPAWNS)
        self.starts = approach(starts)
        self.practice_only = 0
        self.reduced = None
        self.row = torch.full((fields.n, fields.c), -1, dtype=torch.long, device=fields.device)
        self.index = torch.zeros_like(self.row)
        self.blocked = torch.zeros_like(self.row)
        self.attempted = self.row >= 0
        self.context = fields.cars.new_zeros((fields.n, fields.c, 2))
        self.velocity = fields.ball.new_zeros((fields.n, 3))

    def reset(self, restart):
        self.row.masked_fill_(restart[:, None], -1)
        self.index.masked_fill_(restart[:, None], 0)
        self.attempted.masked_fill_(restart[:, None], False)
        self.blocked.masked_fill_(restart[:, None], 0)

    def _nearest(self, q):
        # Avoid a car x library x feature temporary on large field counts.
        cost = (q.square().sum(-1, keepdim=True) + self.starts.square().sum(-1)
                - 2.*(q @ self.starts.T))
        if self.practice_only and self.reduced is not None:
            # Preserve normal exported proposals on the quieter fields.
            cost[..., :self.practice_only].masked_fill_(self.reduced[..., None], torch.inf)
        return cost.min(-1)

    def _propose(self, row, index, launch):
        proposal = self.launches[row.clamp(0, len(SPAWNS)-1), index]
        if len(self.starts):
            demo_move = self.actions[row.clamp(0, len(self.starts)-1), index.clamp_max(LENGTH-1)]
            proposal = torch.where(launch[..., None], proposal, demo_move)
        return proposal

    def _output(self, features):
        w1, b1, w2, b2 = self.network
        return linear(linear(features, w1, b1).tanh(), w2, b2)

    def select(self, x, raw, demo, *, training=False):
        launch = x[..., 13].bool()
        valid = ~demo.bool()
        lead = launch & (x[..., 26] == 0)
        fresh = lead & ~self.attempted
        leaving = self.attempted & ~launch
        self.attempted.logical_or_(lead).logical_and_(launch)
        line = (4100*x[..., 0]).round()
        error, spawn = (line[..., None] - self.spawns).abs().min(-1)
        eligible = fresh & (error <= 64) & (x[..., 3:6].norm(dim=-1)*2300 <= 300)

        velocity = x[:, 0, 18:21]
        changed = (velocity-self.velocity).norm(dim=-1) > .1
        interrupt = ((self.context != x[..., 26:28]).any(-1) | changed[:, None]
                     | x[..., 14].bool() | leaving | ~valid)
        self.context.copy_(x[..., 26:28])
        self.velocity.copy_(velocity)
        blocked = self.blocked.masked_fill(interrupt | launch, 0)
        self.blocked.copy_((blocked-1).clamp_min(0))

        continuing = (self.row >= 0) & valid & (lead | (~launch & ~interrupt))
        index = self.index.masked_fill(~continuing, 0)
        row = torch.where(continuing, self.row, torch.where(eligible, spawn, -1))
        if len(self.starts):
            best, nearby = self._nearest(approach(x))
            row = torch.where(~launch & ~continuing & (blocked == 0) & (best < 1.), nearby, row)
        proposal = self._propose(row, index, launch)
        available = valid & (row >= 0) & (~launch | (lead & proposal.any(-1)))
        length = torch.where(launch, STEPS, LENGTH)
        features = torch.cat((x[..., :STATE], proposal,
                              torch.stack((launch, index/length, index > 0), -1)), -1)
        output = self._output(features)
        gate = torch.where(launch, 5.5, torch.where(index > 0, 4.5, 2.1))
        odds = output[..., 13]+gate
        mean, log_std, shift = _parameters(output, torch.tanh)
        toggles = shift - torch.where(launch, 8., 6.)[..., None]
        if training:
            # Per-decision identity for retrospective practice accounting.
            # Never include a kickoff in the open-play proposal namespace.
            self.proposal = row.masked_fill(~available | launch, -1)
            taken = available & (torch.rand_like(odds) < odds.sigmoid())
            mean = mean + log_std.exp()*torch.randn_like(mean)
            flips = torch.rand_like(toggles) < toggles.sigmoid()
            # Preserve the unsaturated sample. The observation prefix is
            # already present in the rollout. Keep a fixed graph shape.
            record = torch.cat((available[..., None], features[..., STATE:], output,
                                mean, flips), -1)
        else:
            taken = available & (odds >= 0)
            flips = toggles >= 0
        full = mean.sign()*((mean.abs()-.85)/.15).clamp(0., 1.)
        precision = torch.cat((.02*mean[..., :2]+.98*full[..., :2],
                               .002*mean[..., 2:]+.998*full[..., 2:]), -1)
        normal = .04*mean + .96*mean.sign()*((mean.abs()-1.)/.09).clamp(0., 1.)
        offset = torch.where(launch[..., None], precision, normal)
        axes = proposal[..., :5]
        axes = (axes + offset*(1.+axes.abs())).clamp(-1., 1.)
        buttons = proposal[..., 5:].bool() ^ flips
        controls = torch.where(taken[..., None], torch.cat((axes, buttons), -1), raw)
        self.blocked.masked_fill_(available & ~launch & ~taken, 3)
        more = taken & (index+1 < length)
        self.row.copy_(row.masked_fill(~more, -1))
        self.index.copy_((index+1).masked_fill(~more, 0))
        return (controls, taken, record) if training else (controls, taken)


class Choices:
    """Device counterpart of match_moves.Batch for launches and saved runs.

    The previous car state determines whether a proposal exists. Its gate
    contributes to both acceptance and rejection. Only the chosen control
    branch contributes its action probability.
    """
    width = 1 + 11 + 14 + 8

    def __init__(self, strategy, x, raw, records):
        if strategy is None or records.shape != (len(x), self.width):
            raise ValueError("Expected a movement strategy and one record per row")
        self.model, self.optimizer = strategy.model, strategy.optimizer
        self.available = records[:, 0].bool()
        self.features = torch.cat((x[:, :STATE], records[:, 1:12]), -1)
        self.output = records[:, 12:26]
        self.adjustment = records[:, 26:]
        self.taken = (~raw).float()
        launch = self.features[:, -3].bool()
        self.gate = torch.where(launch, 5.5, torch.where(self.features[:, -1] > 0, 4.5, 2.1))
        self.bias = torch.where(launch, -8., -6.)
        buttons = self.adjustment[:, 5:]
        valid = (torch.isfinite(records).all() & (records[:, 0] == self.available).all()
                 & (self.available | raw).all() & ((buttons == 0.) | (buttons == 1.)).all()
                 & (torch.isclose(self.model(self.features), self.output, atol=.0005).all(-1)
                    | ~self.available).all())
        ok, self.offered, self.launches = torch.stack((
            valid, self.available.sum(), (launch & ~raw).sum())).tolist()
        if not ok:
            raise ValueError("Stale or invalid movement rollout")

    def dist(self, rows, old=False):
        from torch.distributions import Normal, Bernoulli
        out = self.output[rows] if old else self.model(self.features[rows])
        mean, log_std, shift = _parameters(out, torch.tanh)
        return (Bernoulli(logits=out[:, 13]+self.gate[rows], validate_args=False),
                Normal(mean, log_std.exp(), validate_args=False),
                Bernoulli(logits=shift+self.bias[rows, None], validate_args=False))

    def likelihood(self, rows, dist, raw):
        gate, analog, toggles = dist
        sample = self.adjustment[rows]
        branch = analog.log_prob(sample[:, :5]).sum(1) + toggles.log_prob(sample[:, 5:]).sum(1)
        return (self.available[rows]*gate.log_prob(self.taken[rows])
                + torch.where(self.taken[rows].bool(), branch, raw))

    def entropy(self, rows, dist, raw):
        gate, analog, toggles = dist
        branch = analog.entropy().sum(1) + toggles.entropy().sum(1)
        # The gate should not prefer one branch just because its controls
        # have wider dispersion.
        return raw + self.available[rows]*(gate.entropy()+gate.probs.detach()*(branch-raw))

    def divergence(self, raw):
        from torch.distributions import kl_divergence
        prev = self.dist(slice(None), old=True)
        a, b, c = (kl_divergence(p, q) for p, q in zip(prev, self.dist(slice(None))))
        # Chain rule, including the alternate controls even when not chosen.
        return raw + self.available*(a+prev[0].probs*(b.sum(1)+c.sum(1)-raw))
