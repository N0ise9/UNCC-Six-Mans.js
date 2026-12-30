"""Training-only control sequences, individual car motion and ball outcomes.

Each example contains sixteen 8-value predictions. The first four concern the
driver. Each group at 500 and 1000 ms contains two teammate roles, three
opponent roles, then the ball. Both car groups are
ranked by current ball distance. Future samples retain the chosen native seat.
Unknown observations and unavailable futures have no loss or gradient.
"""
import torch
from torch.nn import functional as F

from league_reconstruction import _links


HORIZONS = (.10, .25, .50, 1.)
WIDTH = 8*(len(HORIZONS)+2*(2+3+1))


def _times(rows):
    # Use native intervals. Insert an impassable gap for every discontinuity,
    # including a score, a kickoff flag change, or a non-increasing timestamp.
    # A repeated segment ID or score later on cannot rejoin that earlier play.
    dt = rows[1:, 0]-rows[:-1, 0]
    elapsed = torch.where(_links(rows).squeeze(-1), dt, 2.)
    clock = torch.cat((rows.new_zeros(1), elapsed.cumsum(0)))
    wanted = torch.stack([clock+seconds for seconds in HORIZONS], 1)
    after = torch.searchsorted(clock, wanted-.0001).clamp_max(len(rows)-1)
    before = (after-1).clamp_min(0)
    later = clock[after]-wanted
    index = torch.where(wanted-clock[before] < later, before, after)
    # Demand actual coverage through the requested horizon. Do not simply
    # clamp the final actions forward when the source ends mid-sequence.
    valid = (later >= -.0001) & (later <= .055)
    return index, valid, clock[index]-clock[:, None]


def _buttons(actions, at):
    # A tap between samples still matters. A missing packet leaves an
    # interval unknown unless a positive observation already proves use.
    # Intervals are disjoint (previous endpoint, current endpoint].
    button = actions[..., 5:]
    counts = torch.cat((button == 1, button == 0), -1).cumsum(0, dtype=torch.int32)
    prefix = counts[at]
    hits, released = (prefix-torch.cat((counts[:, None], prefix[:, :-1]), 1)).chunk(2, -1)
    t = torch.arange(len(at), device=at.device)[:, None]
    span = at-torch.cat((t, at[:, :-1]), 1)
    used = (hits > 0).float().masked_fill((hits == 0) & (released != span[..., None, None]), torch.nan)
    return used


def _roles(pos, ball):
    # Within each team sort by *current* distance to the ball. Every observer
    # gets two ally slots then three opponent slots. Mask absent or tied roles
    # rather than teaching an arbitrary replay roster ID as a tiebreaker.
    # The native reader keeps the same blue-then-orange player roster across
    # the recording. A seat maps to the same player throughout, independent
    # of the encoder's intercept ranking. No player ID reaches the policy.
    c = pos.shape[1]
    seats = torch.arange(c, device=pos.device)
    blue = seats < c//2
    opponent = blue[:, None] != blue
    distance = (pos-ball[:, None]).norm(dim=-1)
    key = distance[:, None]+opponent.float()*32768.
    value, order = key.masked_fill(seats[:, None] == seats, torch.inf).sort(-1)
    tied = value[..., 1:]-value[..., :-1] < .1
    usable = ~(F.pad(tied, (1, 0)) | F.pad(tied, (0, 1)))
    allies = c//2-1

    def slots(x):
        return torch.cat((F.pad(x[..., :allies], (0, 2-allies)),
                          F.pad(x[..., allies:-1], (0, 3-c//2))), -1)

    sign = 2*blue.float()-1
    direction = torch.stack((sign, sign, torch.ones_like(sign)), -1)
    return slots(order), slots(usable), direction


def _cars(cars, at, used, order, valid, direction):
    # Track the same individual through both horizons, regardless of who
    # ends up closest. Future position change is already in league_imitation.
    dv = (cars[at, :, 3:6]-cars[:, None, :, 3:6])/2300.
    q = cars[at, :, 6:10]
    norm = q.square().sum(-1)
    x, y, z, w = q.unbind(-1)
    k = 2./norm.clamp_min(1.e-8)
    front = torch.stack((1-k*(y*y+z*z), k*(x*y+w*z), k*(x*z-w*y)), -1)
    front.masked_fill_((norm-1.).abs()[..., None] > .01, torch.nan)
    # Use a positive jump or boost anywhere in each half-second window.
    a = used[:, :3, :, :2]
    activated = (a == 1.).any(1)
    first = activated.float().masked_fill(~a.isfinite().all(1) & ~activated, torch.nan)
    buttons = torch.stack((first, used[:, 3, :, :2]), 1)
    motion = torch.cat((dv, front, buttons), -1).transpose(1, 2)
    src = torch.arange(len(cars), device=cars.device)[:, None, None]
    others = motion[src, order].transpose(2, 3)
    others[..., :6].mul_(direction.repeat(1, 2)[None, :, None, None])
    return others.masked_fill_(~valid[:, :, None, :, None], torch.nan)


def _ball(rows, at, dt, direction):
    # Measure how much the recorded path bends away from a straight coast,
    # including hits, bounces and gravity. All vectors face the observer's
    # attacking direction on both colors. Also detect an actual fast entry
    # toward either goal lane during each half-second interval.
    pos, vel = rows[:, 7:10], rows[:, 10:13]
    change = (vel[at]-vel[:, None])/6000.
    departure = (pos[at]-pos[:, None]-vel[:, None]*dt[..., None])/3000.
    motion = torch.cat((change, departure), -1)[:, None]*direction.repeat(1, 2)[None, :, None]
    x, y, z = pos.unbind(-1)
    lane = (x.abs() < 1000.) & (z < 750.)
    positive = lane & (y > 3400.) & (vel[:, 1] > 450.)
    negative = lane & (y < -3400.) & (vel[:, 1] < -450.)
    counts = torch.stack((positive, negative), -1).cumsum(0, dtype=torch.int32)
    finish = counts[at]
    observed = finish > torch.cat((counts[:, None], finish[:, :1]), 1)
    threats = torch.where(direction[None, :, None, :1] > 0, observed[:, None], observed.flip(-1)[:, None])
    return torch.cat((motion, threats.float()), -1)


def _build(rows, actions):
    n, c = actions.shape[:2]
    cars = rows[:, 16:].reshape(n, c, 21)
    at, valid, dt = _times(rows)
    used = _buttons(actions, at)
    axes = actions[at, :, :5]
    controls = torch.cat((axes, used), -1).masked_fill_(~valid[..., None, None], torch.nan)
    order, usable, direction = _roles(cars[..., :3], rows[:, 7:10])
    others = _cars(cars, at[:, 2:], used, order, usable, direction)
    ball = _ball(rows, at[:, 2:], dt[:, 2:], direction)
    world = torch.cat((others, ball.unsqueeze(3)), 3)
    world.masked_fill_(~valid[:, None, 2:, None, None], torch.nan)
    return torch.cat((controls.transpose(1, 2).flatten(2), world.flatten(2)), -1)


def _with_plan(rows, actions):
    from league_intent import targets as intent
    return torch.cat((_build(rows, actions), intent(rows, actions)), -1)


class _Graph:
    capacity = 12288

    def __init__(self, rows, actions):
        self.owner = torch.cuda.current_stream(rows.device)
        self.rows = rows.new_zeros(self.capacity, rows.shape[1])
        self.actions = actions.new_zeros(self.capacity, *actions.shape[1:])
        side = torch.cuda.Stream(rows.device)
        side.wait_stream(self.owner)
        with torch.cuda.stream(side):
            _with_plan(self.rows, self.actions)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.output = _with_plan(self.rows, self.actions)
        self.owner.wait_stream(side)

    def run(self, rows, actions):
        n = len(rows)
        self.rows[:n].copy_(rows)
        self.actions[:n].copy_(actions)
        if n < self.capacity:
            # Equal timestamps force a cut, so the final true packet can
            # never see any target from unused slots or a previous recording.
            self.rows[n:].copy_(rows[-1:])
            self.actions[n:].zero_()
        self.graph.replay()
        return self.output[:n].clone()


_GRAPHS = {}


@torch.no_grad()
def targets(rows, actions, *, planning=False):
    """Generate labels on the source device before cutting context or shuffling."""
    if (rows.ndim != 2 or rows.shape[1] not in (58, 100, 142)
            or actions.shape != (len(rows), (rows.shape[1]-16)//21, 8)
            or rows.device != actions.device):
        raise ValueError("Expected native Soccar rows with aligned eight-channel controls")
    if len(rows) < 2:
        from league_intent import WIDTH as intents
        return rows.new_full((*actions.shape[:2], WIDTH+(intents if planning else 0)), torch.nan)
    if (not rows.is_cuda or rows.dtype != torch.float32 or actions.dtype != torch.float32
            or not 256 <= len(rows) <= _Graph.capacity or torch.cuda.is_current_stream_capturing()):
        return _with_plan(rows, actions) if planning else _build(rows, actions)
    key = rows.device, rows.shape[1]
    if key not in _GRAPHS and torch.cuda.mem_get_info(rows.device)[0] >= 2*2**30:
        try:
            _GRAPHS[key] = _Graph(rows, actions)
        except (RuntimeError, NotImplementedError, MemoryError):
            _GRAPHS[key] = None
    graph = _GRAPHS.get(key)
    if graph is not None and torch.cuda.current_stream(rows.device) == graph.owner:
        output = graph.run(rows, actions)
        return output if planning else output[..., :WIDTH]
    return _with_plan(rows, actions) if planning else _build(rows, actions)


def objective(prediction, labels):
    """Masked per-example regression and button/event losses for a linear head."""
    if prediction.ndim != 2 or prediction.shape != labels.shape or prediction.shape[1] != WIDTH:
        raise ValueError("Expected flattened large-driver predictions and targets")
    valid = labels.isfinite()
    pred = prediction.masked_fill(~valid, 0.)
    truth = labels.masked_fill(~valid, 0.)

    def loss(start, end, channels):
        p = pred[:, start:end].reshape(len(pred), (end-start)//8, 8)
        t = truth[:, start:end].reshape_as(p)
        m = valid[:, start:end].reshape_as(p)
        axes = F.smooth_l1_loss(p[..., :channels], t[..., :channels], beta=.2, reduction="none")
        events = F.binary_cross_entropy_with_logits(p[..., channels:], t[..., channels:], reduction="none")
        total = (torch.cat((axes, events), -1)*m).sum((1, 2))
        return total/m.sum((1, 2)).clamp_min(1)

    # Equal world weighting across team sizes despite unavailable teammate slots.
    return .5*loss(0, 32, 5)+.5*loss(32, WIDTH, 6)
