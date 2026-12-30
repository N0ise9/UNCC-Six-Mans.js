"""Supervise the deployed direct driver. Future physics is a target, never an input."""
from copy import deepcopy
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from match_freedom import HIDDEN, _parameters
from match_policy import BASE_WIDTH
from neural_features import V3_WIDTH

SOURCE_WEIGHT = {"pro": 1., "ssl": .95, "elite": .65}
FORECAST = 9 + 9 + 15 + 5
BATCH = 4096


class Lesson(NamedTuple):
    x: torch.Tensor
    actions: torch.Tensor
    future: torch.Tensor
    weight: torch.Tensor


def _future(rows, cars):
    """Team-relative trajectories, nearby cars and likely next personal contact."""
    n, c = cars.shape[:2]
    t, segment = rows[:, 0].contiguous(), rows[:, 2]
    pos, ball = cars[..., :3], rows[:, None, 7:10]
    direction = rows.new_tensor([[1, 1, 1]]*(c//2)+[[-1, -1, 1]]*(c//2))
    result = []

    def later(seconds):
        at = torch.searchsorted(t, t+seconds).clamp_max(n-1)
        ok = (segment == segment[at]) & ((t[at]-t-seconds).abs() <= .075)
        return at, ok

    for seconds in (.25, 1., 3.):
        at, ok = later(seconds)
        for p, speed in ((pos, 2300.), (ball, 4600.)):
            delta = (p[at]-p)*direction/(speed*seconds)
            result.append(delta.masked_fill(~ok[:, None, None], torch.nan))

    # Order the other seats by current distance within team, then opponent.
    distance = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
    team = direction[:, 0]
    distance += (team[:, None] != team)*25000.
    distance.diagonal(dim1=-2, dim2=-1).fill_(torch.inf)
    order = distance.argsort(-1)[..., :-1]
    at, ok = later(1.)
    others = (pos[at]-pos)[torch.arange(n, device=rows.device)[:, None, None], order]
    others = others*direction[:, None]/2300.
    result.append(F.pad(others.flatten(2).masked_fill(~ok[:, None, None], torch.nan),
                        (0, (6-c)*3), value=torch.nan))

    # Strong impulses near a single car are evidence of a touch. Skip ambiguous
    # bounces and 50/50s instead of teaching a guessed attribution.
    gap = (pos-ball).norm(dim=-1)
    near = gap.topk(2, largest=False).values
    dv = rows[:, 10:13]-rows[:, 10:13].roll(1, 0)
    dv[:, 2] += 650.*(t-t.roll(1))
    clear = (ball[:, 0, 0].abs()<3950) & (ball[:, 0, 1].abs()<4970)
    certain = (dv.norm(dim=-1)>200) & (segment==segment.roll(1)) & clear
    certain[0] = False
    contact = (gap<240) & (near[:, 1:]>290) & certain[:, None]
    idx = torch.arange(n, device=rows.device)[:, None]
    hit = torch.where(contact, idx, n).flip(0).cummin(0).values.flip(0)
    safe = hit.clamp_max(n-1)
    dt = t[safe]-t[:, None]
    soon = (dt<=1.) & (hit<n) & (segment[safe]==segment[:, None])
    at, ok = later(1.)
    result.extend([soon.float().masked_fill(~(ok[:, None] | soon), torch.nan).unsqueeze(-1),
                   dt.masked_fill(~soon, torch.nan).unsqueeze(-1)])
    at, ok = later(.25)
    flight = (ball[at[safe], 0]-ball[safe, 0])*direction/1150.
    result.append(flight.masked_fill(~(soon & ok[safe])[..., None], torch.nan))
    return torch.cat(result, -1)


@torch.no_grad()
def lesson(frames, source, device):
    from league_replay_air import infer
    from league_replay_features import encode
    x = encode(frames, device)
    rows = torch.as_tensor(frames, device=device)
    n, c = x.shape[:2]
    cars = rows[:, 16:].reshape(n, c, 21)
    buttons = cars[..., 16:19].clone()
    # Active dodge/double jump flags may span many frames. Only the rising
    # edge is evidence for a second press. Do not label a held dodge as jump.
    other = cars[..., 19:21]
    new = ((other > .5) & (other.roll(1, 0) == 0)).any(-1)
    new &= (rows[:, 2] == rows[:, 2].roll(1))[:, None]
    new[0] = False
    buttons[..., 0].masked_fill_(new, 1.)
    air = infer(frames, device)
    actions = torch.cat((cars[..., 14:16], air, buttons), -1)
    future = _future(rows, cars)
    if not torch.isfinite(x).all() or actions.isinf().any() or future.isinf().any():
        raise ValueError("Nonfinite replay observation or target")
    return Lesson(x.flatten(0, 1), actions.flatten(0, 1), future.flatten(0, 1),
                  x.new_full((n*c,), SOURCE_WEIGHT[source]))


def combine(games):
    return Lesson(*(torch.cat(part) for part in zip(*games, strict=True)))


def mask_history(x, keep):
    """The main decision and the midpoint carry previous inputs separately."""
    x[:, -17:-9] *= keep
    start = BASE_WIDTH+V3_WIDTH
    x[:, start:start+12] *= keep


def perturb_history(x, probability=.85):
    """Train recovery from a different last command, including held buttons.

    Zeroing input alone creates a recognizable missing-data token. Swapping in
    another seat's actual command keeps the previous-control fields realistic.
    """
    i = torch.randperm(len(x), device=x.device)
    swap = torch.rand((len(x), 1), device=x.device) < probability
    start = BASE_WIDTH+V3_WIDTH
    for v in (x[:, -17:-9], x[:, start:start+12]):
        v.copy_(torch.where(swap, v[i], v))
        v[:, 2:5] = torch.where(swap, torch.rand_like(v[:, 2:5])*2-1, v[:, 2:5])


def _counts(raw, bias, y):
    """Aggregate denominators before computing rates. Never count missing labels."""
    mean, _, shift = _parameters(raw, torch.tanh)
    analog = (mean[:, :2].clamp(-1., 1.)-y[:, :2]).abs()
    press = shift+bias >= 0
    valid = y[:, 5:].isfinite()
    target = y[:, 5:] > .5
    return torch.cat((analog.nansum(0), analog.isfinite().sum(0),
                      (press & target).sum(0), (press & valid).sum(0), target.sum(0)))


def scores(counts):
    if not counts:
        return None
    s = [sum(col) for col in zip(*counts, strict=True)]
    if not min(s[2:4]) or not min(s[10:13]):
        return None
    throttle, steer = [err/n for err, n in zip(s[:2], s[2:4])]
    jump, boost, slide = [200*s[i]/max(1, s[i+3]+s[i+6]) for i in range(4, 7)]
    # Equal influence for each action. Never pressing a button earns zero F1.
    value = (200.-50.*(throttle+steer)+jump+boost+slide)/5
    return dict(throttle=round(throttle, 5), steer=round(steer, 5), jumpF1=round(jump, 3),
                boostF1=round(boost, 3), slideF1=round(slide, 3), score=round(value, 3))


class Imitation:
    """Separate Adam state and a disposable prediction head on the driver's trunk."""
    def __init__(self, driver, saved=None):
        self.driver = driver
        self.device = driver.bias.device
        self.original = deepcopy(driver.model).requires_grad_(False)
        self.candidate = deepcopy(self.original)
        self.head = nn.Linear(HIDDEN, FORECAST).to(self.device)
        self.params = list(driver.model.parameters())+list(self.head.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=.00025)
        if saved:
            self.original.load_state_dict(saved["original"])
            self.candidate.load_state_dict(saved["candidate"])
            self.head.load_state_dict(saved["head"])
            self.optimizer.load_state_dict(saved["optimizer"])

    def state(self):
        return dict(original=self.original.state_dict(), candidate=self.candidate.state_dict(),
                    head=self.head.state_dict(),
                    optimizer=self.optimizer.state_dict())

    @torch.no_grad()
    def update_candidate(self):
        # Keep Adam on the full-rate learner. Smooth the weights used for
        # export and independent play once per accepted wave, never per frame.
        for target, current in zip(self.candidate.parameters(), self.driver.model.parameters(), strict=True):
            target.lerp_(current, .025)

    @torch.no_grad()
    def evaluate(self, data):
        return [_counts(model(data.x), self.driver.bias, data.actions).tolist()
                for model in (self.candidate, self.original)]

    def fit(self, data, passes):
        n = len(data.x)
        model = self.driver.model
        trunk = model[:-1]
        positive = data.x.new_tensor([6., 1.6, 4.])
        batches = 0
        # Keep all tails, spreading the examples evenly across minibatches.
        for _ in range(passes):
            perm = torch.randperm(n, device=self.device)
            for ids in perm.chunk((n+BATCH-1)//BATCH):
                x, y, z, weight = (v[ids] for v in data)
                anchor = self.original(x)
                # A replay contains long runs of identical commands. Occasionally
                # drop the last command so copying it cannot solve the problem.
                perturb_history(x)
                hidden = trunk(x)
                raw = model[-1](hidden)
                mean, _, shift = _parameters(raw, torch.tanh)
                known = y.isfinite()
                target = y.nan_to_num()
                analog = F.smooth_l1_loss(mean, target[:, :5], beta=.18, reduction="none")
                axes = analog*known[:, :5]
                # Avoid saturated tanh gradients locking an axis at full travel.
                latent = torch.atanh(target[:, :2].clamp(-1, 1)/1.1)
                unstick = ((raw[:, :2]-latent).abs()*known[:, :2]).sum(1)
                buttons = F.binary_cross_entropy_with_logits(
                    shift+self.driver.bias, target[:, 5:], pos_weight=positive, reduction="none")
                # Preserve unobserved air controls, noise scales and critic.
                keep = (raw-anchor).square()
                preserve = (keep[:, 2:5]*~known[:, 2:5]).mean(1)+keep[:, 5:10].mean(1)+keep[:, 13]
                prediction = self.head(hidden)
                forecast = F.smooth_l1_loss(prediction, z.nan_to_num(), beta=.2,
                                            reduction="none")*z.isfinite()
                motion = (forecast[:, :18].mean(1)+forecast[:, 18:33].mean(1)
                          +forecast[:, 33:].sum(1))
                loss = (axes[:, :2].sum(1)+.18*axes[:, 2:].sum(1)+.08*unstick
                        +.55*(buttons*known[:, 5:]).sum(1)+.3*motion+.025*preserve)
                self.optimizer.zero_grad(set_to_none=True)
                (loss*weight).mean().backward()
                nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
                self.optimizer.step()
                batches += 1
        return batches
