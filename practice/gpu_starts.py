"""Generate validated competitive Academy starts once before each GPU rollout."""
from functools import lru_cache
from numbers import Integral
from random import Random

import RocketSim as rs
import torch

from contested_starts import AREAS, _scene, reset
from simulation import Simulation


@lru_cache(maxsize=3)
def _template(size):
    # This arena only supplies initial states. No controls or physics steps
    # run on it, including between two seeds. The independent ground checks
    # inside contested_starts have their own arena.
    return Simulation(0, size)


def _validate(size, area, tier, seeds, sides):
    if (type(size) is not int or size not in (1, 2, 3) or type(tier) is not int or not 1 <= tier <= 7
            or area not in AREAS or (area == "passing" and size == 1)
            or not len(seeds) or len(seeds) != len(sides)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in seeds)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i not in (0, 1) for i in sides)):
        raise ValueError("Expected one valid seed and side per competitive field")


def prepare(size, area, tier, seeds, sides):
    """Pack the reference RocketSim starts for compatibility and parity tests."""
    _validate(size, area, tier, seeds, sides)
    sim = _template(size)
    cars = sim._cars[::2] + sim._cars[1::2]
    starts = []
    for seed, side in zip(seeds, sides, strict=True):
        sim._random = Random(int(seed))
        reset(sim, area, int(side), tier)
        frame = sim.neural_frame(0)
        if frame.kickoff != (area == "kickoff") or any(wait for *_, wait in frame.pads):
            raise ValueError("Expected fresh start with all pads active")
        row = [*frame.ball, *frame.velocity, *frame.spin]
        for car in cars:
            state = car.get_state()
            if state.is_demoed or not state.is_on_ground or not state.has_flip_or_jump():
                raise ValueError("Only fresh grounded cars can start GPU Academy plays")
            basis = state.rot_mat
            for vector in (state.pos, state.vel, state.ang_vel, basis.forward, basis.right, basis.up):
                row.extend(vector.as_tuple())
            row.append(state.boost)
        starts.append(row)
    return torch.tensor(starts, dtype=torch.float32, device="cpu")


class _Draws:
    """Draw all random values for a candidate pool on its field's device."""
    def __init__(self, count, rng, device):
        self.draws = iter(torch.rand((48, count), generator=rng, device=device))

    def random(self):
        return next(self.draws)

    def uniform(self, low, high):
        return low + self.random()*(high-low)

    def choice(self, options):
        if isinstance(options, tuple):
            # The only non-pad choice in _scene is which wing to play on.
            if options != (-1, 1):
                raise ValueError("Unknown wing choice")
            return torch.where(self.random() < .5, -1., 1.)
        rows = options.index_select(0, (self.random()*len(options)).long())
        return rows[:, 0], rows[:, 1], rows[:, 2].bool()


def _pack(ball, positions, yaw, speed, boost):
    """Pack horizontal poses in the bridge's public-state format."""
    rows = ball.new_zeros((len(ball), 9+19*yaw.shape[1]))
    rows[:, :6] = ball
    c = rows[:, 9:].view(len(ball), -1, 19)
    c[..., :2] = positions
    c[..., 2] = 17.
    c[..., 9] = c[..., 13] = yaw.cos()
    c[..., 10] = yaw.sin()
    c[..., 12] = -c[..., 10]
    c[..., 17] = 1.
    c[..., 3:5] = speed[..., None]*c[..., 9:11]
    c[..., 18] = boost
    return rows


def _opening(n, size, rng, device):
    """Distinct legal spawn slots, with the same assignment for both colors."""
    from math import pi
    table = torch.tensor([(-2048., -2560., pi/4), (2048., -2560., 3*pi/4),
                          (-256., -3840., pi/2), (256., -3840., pi/2), (0., -4608., pi/2)],
                         device=device)
    ids = torch.rand((n, 5), generator=rng, device=device).argsort(-1)[:, :size]
    places = table.index_select(0, ids.reshape(-1)).view(n, size, 3)
    pos, yaw = places[..., :2], places[..., 2]
    pos = torch.cat((pos, -pos), 1)
    yaw = torch.cat((yaw, yaw+pi), 1)
    ball = places.new_zeros((n, 6))
    ball[:, 2] = rs.RLConst.BALL_REST_Z
    return _pack(ball, pos, yaw, torch.zeros_like(yaw),
                 torch.full_like(yaw, rs.RLConst.BOOST_SPAWN_AMOUNT))


def _clear(ball, cars, pads, area):
    """Screen every seat for initial contact, pad pickups and steering room."""
    count = cars.shape[1]
    pos = cars[..., :2]
    offset = ball[:, None, :2]-pos
    absolute = pos.abs()
    clear = ((absolute[..., 0] <= 3650) & (absolute[..., 1] <= 4740)
             & (absolute.sum(-1) <= 7250) & (offset.square().sum(-1) >= 370**2))
    delta = pos[:, :, None]-pos[:, None]
    own = torch.eye(count, device=pos.device, dtype=torch.bool)
    clear &= ((delta.square().sum(-1) >= 410**2) | own).all(-1)
    gap = pos[:, :, None]-pads[None, None, :, :2]
    clear &= (gap.square().sum(-1) >= (205+60*pads[:, 2]).square()).all(-1)
    if area != "aerial":
        # Same 40 samples of straight-line coast and acceleration as _steering_room.
        t = torch.arange(1, 41, device=pos.device, dtype=pos.dtype)/15.
        team = count//2
        dx, dy = (offset[:, :team, None] + t[:, None]*ball[:, None, None, 3:5]).unbind(-1)
        angle, speed = cars[:, :team, 2:4].unbind(-1)
        fx, fy = angle.cos()[..., None], angle.sin()[..., None]
        along, across = dx*fx+dy*fy, dy*fx-dx*fy
        speed = speed[..., None]
        coast = torch.minimum(t, speed/525.)
        burn = torch.minimum(t, (2300.-speed)/1450.)
        drift = coast*(speed-262.5*coast)
        boost = burn*(speed+725.*burn)+2300.*(t-burn)
        error = torch.minimum((along-drift).square(), (along-boost).square())+across.square()
        clear[:, :team] &= (error >= 215**2).all(-1)
    return clear.all(-1)


def _feasible(rows, area):
    """Estimate intervention time using the same trajectory as the CUDA policy."""
    from gpu_observations import _constants, _flight, _intercepts
    n = len(rows)
    packed = rows[:, 9:].view(n, -1, 19)
    cars = packed.clone()
    cars[..., 12:16] = packed[..., 15:19]
    cars[..., 16:18] = 1.
    cars[..., 18] = 0.
    t = _constants(rows.device, cars.shape[1])[5]
    path, valid, scored = _flight(rows[:, :9], t)
    arrivals = _intercepts(cars, path, valid, t, cars[..., 9:11])[0]
    if area == "defense":
        # Require a chance to block before the goal line, including some
        # margin for the difference between the analytic and real trajectory.
        goal = scored.int().argmax(-1)/30.
        return scored.any(-1) & (arrivals[:, 0]+.10 < goal)
    margin = .10 if area == "dribble" else 0.
    return arrivals[:, 0]+margin <= arrivals[:, 1:].amin(-1)


def _first(mask, budget):
    """Take up to budget valid indices without a device-to-host index copy."""
    ids = torch.arange(len(mask), device=mask.device)
    order = torch.where(mask, ids, ids+len(mask))
    return order.topk(budget, largest=False).indices


def _active(fields, area, rows):
    """Require an actual control decision, with three passive GPU rollouts.

    Test a separate copy of the primary learner without the other cars.
    The dummy in the opposite net never approaches the play. Check all
    three seconds for contact, including a touch deflected off the wall.
    """
    n = len(rows)
    probe = fields.probe(n*3)
    setup = rows.new_zeros((n, 9+2*19))
    setup[:, :28] = rows[:, :28]
    # Park one dummy against the distant back wall.
    setup[:, 28:] = rows.new_tensor((0., 5600., 17., 0., 0., 0., 0., 0., 0.,
                                    0., -1., 0., 1., 0., 0., 0., 0., 1., 0.))
    probe.load_device(setup.repeat(3, 1), 71)
    valid = ~probe.passive_contacts()
    if area == "boost":
        valid &= probe.cars[:n, 0, 15] <= rows[:, 27]+.1
    if area == "defense":
        valid &= (probe.scores[:, 1] > 0).view(3, n).all(0)
    return valid


def _candidates(fields, area, tier, n, rng):
    """Rejection sampling with fixed tensor sizes instead of per-car retries."""
    from gpu_observations import PADS
    device, size = fields.device, fields.c//2
    pads = torch.tensor([(x, y, float(i >= 28)) for i, (x, y) in enumerate(PADS)], device=device)
    choices = [i for i, (x, y) in enumerate(PADS) if abs(x) >= 990 and -2420 < y <= 0]
    table = pads.index_select(0, torch.tensor(choices, device=device))
    attempts = max(128, 20*n)
    samples = _Draws(attempts, rng, device)
    values, ours, theirs = _scene(samples, area, size, tier, table, batch=torch)
    ball = torch.stack([v if torch.is_tensor(v) else values[0].new_full((attempts,), v)
                        for v in values], -1)
    cars = torch.stack([torch.stack(seat, -1) for seat in ours+theirs], 1)
    mask = _clear(ball, cars, pads, area)
    budget = n if area == "aerial" else n + max(4, n//3)
    ids = _first(mask, 2*budget)
    good = mask.index_select(0, ids)
    seats = cars.index_select(0, ids)
    rows = _pack(ball.index_select(0, ids), seats[..., :2], *seats[..., 2:].unbind(-1))
    if area in ("defense", "boost", "dribble"):
        good &= _feasible(rows, area)
    ids = _first(good, budget)
    rows = rows.index_select(0, ids)
    good = good.index_select(0, ids)
    if area != "aerial":
        good &= _active(fields, area, rows)
    return rows, good


def _device_rows(fields, area, tier, seeds, sides):
    """Generate one reproducible batch. A repeated seed mirrors the same scene."""
    device = fields.device
    # Only launch metadata is read on the host. Neither observations nor
    # candidate geometry are downloaded to decide which scenarios to keep.
    unique = dict.fromkeys(map(int, seeds))
    seed = sum((i+1)*s for i, s in enumerate(unique))
    rng = torch.Generator(device=device).manual_seed(seed & ((1 << 64)-1))
    n = len(unique)
    if area == "kickoff":
        rows = _opening(n, fields.c//2, rng, device)
    else:
        pools, masks = [], []
        for _ in range(8):
            candidate, good = _candidates(fields, area, tier, n, rng)
            pools.append(candidate)
            masks.append(good)
            rows, ok = torch.cat(pools), torch.cat(masks)
            ids = _first(ok, n)
            # One guard per complete rollout, never one per field or tick.
            if ok.index_select(0, ids).all():
                rows = rows.index_select(0, ids)
                break
        else:
            raise RuntimeError(f"Could not construct valid GPU starts for {area}")
    if n != fields.n:
        index = {s: i for i, s in enumerate(unique)}
        rows = rows.index_select(0, torch.tensor([index[int(s)] for s in seeds], device=device))
    if area != "kickoff":
        orange = torch.tensor(sides, device=device, dtype=torch.bool)
        d = torch.where(orange, -1., 1.)[:, None]
        rows[:, :2] *= d
        rows[:, 3:5] *= d
        cars = rows[:, 9:].view(fields.n, 2, -1, 19)
        for k in (0, 3, 9, 12):
            cars[..., k:k+2] *= d[:, None, None]
        cars.copy_(torch.where(orange[:, None, None, None], cars.flip(1), cars))
    return rows


def load(fields, area, tier, seeds, sides):
    """Replace the complete batch in one native call. The match driver owns its history."""
    if len(seeds) != fields.n:
        raise ValueError("Supply one competitive start for every field")
    if hasattr(fields.dll, "norm_load_device"):
        _validate(fields.c//2, area, tier, seeds, sides)
        fields.load_device(_device_rows(fields, area, tier, seeds, sides), int(seeds[0]))
    else:
        fields.load(prepare(fields.c//2, area, tier, seeds, sides), int(seeds[0]))
