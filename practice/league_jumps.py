"""Rehearse the raw jump button at the actual half-step cadence.

The saved movement library must be replayable at 15 Hz. These examples
are for the 30 Hz driver alone and never become moves, rewards or exams.
"""
import torch
from torch.nn.functional import softplus

from match_freedom import INPUTS
from match_policy import BASE_WIDTH


GROUPS = ("launch", "hold", "release", "flip", "ground")
LIMIT = 192
HORIZON = 36  # half steps from leaving the ground to the first useful touch


def _halves(a, b):
    return torch.stack((a, b), 1).flatten(0, 1)


def _next(v):
    return torch.cat((v[1:], torch.zeros_like(v[:1])))


def contrast(pressed, released):
    # Class-balanced binary loss plus pairwise ranking. Increasing every
    # jump logit by the same amount cannot improve the ranking term.
    binary = .5*(softplus(-pressed).mean()+softplus(released).mean())
    return binary + 4.*softplus(released[None, :]-pressed[:, None]).mean()


@torch.no_grad()
def examples(b):
    """Keep a continuous, single-car flight. Never infer credit across a reset."""
    x, mid = b.x, b.mid_x

    def feature(i):
        return _halves(x[..., i], mid[..., i])

    # An interval cannot teach either half when a saved move, a rival,
    # a goal, or a demo replaced the raw driver's second sample.
    raw = b.policy & b.mid_active & b.learner & ~b.terminal & ~b.contested
    live = _halves(raw, raw) & (feature(13) < .5) & (feature(BASE_WIDTH+19+17) < .5)
    ground = feature(11) > .5
    press = _halves(b.executed[..., 5], b.mid_executed[..., 5]) > .5
    was = feature(-12) > .5
    # The first half's contact is already visible to the second command.
    early = mid[..., 14] > .5
    contact = _halves(early, b.touched & ~early)
    useful = contact & _halves(b.impact > 0., b.impact > 0.) & live
    # Reject immediate turnovers and concessions. Never reach past the
    # available observation window to certify the consequence of a touch.
    safe = ~(b.conceded | b.contested)
    safe = safe & _next(safe) & _next(_next(safe))
    useful &= _halves(safe, safe)
    # At 30 Hz the wheels are usually still in suspension range on the
    # first rising frame. Require the actual impulse AND wheel separation
    # within two samples, retaining the observation before the press.
    vz = feature(5)*2300.
    delayed = _next(ground & ~contact) & _next(_next(live & ~ground & (vz > 75.)))
    lift = (ground & ~was & press & live & ~contact & (feature(14) < .5) & _next(live)
            & (_next(vz) > 75.) & (_next(vz)-vz > 100.) & (~_next(ground) | delayed))
    suspension = ground & torch.cat((torch.zeros_like(lift[:1]), lift[:-1]))
    # Forward scan records the last start or break. The first contact can
    # finish a flight, but a later touch cannot redeem an earlier miss.
    time = torch.arange(len(live), device=x.device)[:, None]
    stop = ~live | (ground & ~suspension) | contact
    start = torch.where(lift, time, -1).cummax(0).values
    previous_stop = torch.where(stop, time, -1).cummax(0).values
    same = (start >= 0) & (start == previous_stop) & (time-start <= HORIZON)
    airborne = ~ground & live & torch.cat((torch.zeros_like(same[:1]), same[:-1]))
    airborne &= time-start <= HORIZON
    high = (feature(2)*2050. > 55.) & ((feature(2)+feature(17))*2050. > 130.)
    finish = useful & airborne & high
    # Propagate each verified contact backwards ONLY to its own takeoff.
    end = torch.where(finish, start, len(live)).flip(0).cummin(0).values.flip(0)
    valid = (same & (end == start)) | finish
    # Save successful no-jump approaches too. Sample a single earlier
    # command for each useful ground contact, not a wall of idle negatives.
    steady = live & ground & ~press & ~was
    stay = steady & ~contact & _next(steady & ~contact) & _next(_next(steady & useful))
    groups = (valid & lift, valid & ~lift & press & was,
              valid & ~lift & ~press & was, valid & ~ground & press & ~was & (feature(12) > .5),
              stay)
    return groups, torch.stack((lift.sum(), (airborne & contact).sum(), finish.sum()))


class JumpPractice:
    """Bounded class-specific FIFO shared by all three league modes."""
    def __init__(self, device, saved=None):
        self.rows = {k: torch.empty((0, INPUTS), device=device) for k in GROUPS}
        self.total = torch.zeros(3, device=device, dtype=torch.long)
        if saved is not None:
            total = saved["total"]
            if (total.shape != (3,) or total.dtype != torch.long or (total < 0).any()
                    or (total[1:] > total[:-1]).any()):
                raise ValueError("Invalid league jump totals")
            self.total.copy_(total)
            for key in GROUPS:
                rows = saved[key]
                if (rows.ndim != 2 or rows.shape[1] != INPUTS or len(rows) > LIMIT
                        or rows.dtype != torch.float32 or not torch.isfinite(rows).all()
                        or rows[:, -8:].any()):
                    raise ValueError("Invalid league jump examples")
                self.rows[key] = rows.to(device, copy=True)

    def state(self):
        return {key: val.detach().to("cpu", copy=True) for key, val in
                dict(self.rows, total=self.total).items()}

    @torch.no_grad()
    def collect(self, batch):
        groups, counts = examples(batch)
        self.total.add_(counts)
        # Only gather the handful of labeled samples. Keep all co-ordinates
        # and model inputs on device, outside CUDA graph capture.
        for name, mask in zip(GROUPS, groups, strict=True):
            indices = mask.nonzero()
            if not len(indices):
                continue
            if len(indices) > 12:
                indices = indices[torch.randperm(len(indices), device=mask.device)[:12]]
            times, seats = indices.unbind(-1)
            frame = times // 2
            x = torch.where((times % 2 == 1)[:, None], batch.mid_x[frame, seats], batch.x[frame, seats])
            self.rows[name] = torch.cat((self.rows[name], x))[-LIMIT:].contiguous()

    def report(self):
        attempts, contacts, useful = self.total.tolist()
        return dict(takeoffs=attempts, contacts=contacts, useful=useful,
                    examples={k: len(rows) for k, rows in self.rows.items()})

    def backward(self, model, bias):
        # Balance takeoff with grounded success and follow-up presses
        # with releases. Never let thousands of quiet frames overwhelm a
        # rare edge, or let the first few discoveries dominate the policy.
        rows = self.rows
        support = min(len(rows["launch"]), len(rows["ground"]))
        if support < 8:
            return
        logits = model(torch.cat(tuple(rows.values())))[:, 10]
        logits = 9.*torch.tanh(logits/9.) + bias[0]
        launch, hold, release, flip, ground = logits.split([len(v) for v in rows.values()])
        loss = contrast(launch, ground)
        for action in (hold, flip):
            n = min(len(action), len(release))
            if n >= 8:
                # Keep the release edge learnable even when both positive
                # classes are present. A held button cannot start a dodge.
                pair = contrast(action, release) + .25*softplus(release).mean()
                loss = loss + .25*min(1., n/48.)*pair
        # Auxiliary imitation only. The original PPO ratio, rewards and
        # joint trust-region check still apply to the resulting update.
        (.025*min(1., support/64.)*loss).backward()
