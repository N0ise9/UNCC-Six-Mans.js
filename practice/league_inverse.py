"""Offline inverse model for missing airborne controls.

The model is fitted exclusively on simulated car transitions with known
commands. No player recordings enter fitting or calibration. Its lookahead
is valid only for offline supervision. It is not part of the driving policy.
"""
from math import isfinite

import numpy as np
import torch
from torch import nn

from league_reconstruction import _clear, _flight_mask, _links
from league_replay_air import _axes, _dot


def _features(a, b, elapsed):
    """Angular change in car axes and elapsed ticks estimated from both poses."""
    q0, q1 = a[..., 6:10], b[..., 6:10]
    q1 = torch.where((_dot(q0, q1) < 0)[..., None], -q1, q1)
    axes = _axes(nn.functional.normalize(q0+q1, dim=-1))
    displacement = 2*(q1[..., :3]*q0[..., 3:] - q0[..., :3]*q1[..., 3:]
                       + torch.cross(q0[..., :3], q1[..., :3], dim=-1))
    w0, w1 = a[..., 10:13], b[..., 10:13]
    v0, v1 = a[..., 3:6], b[..., 3:6]
    # Packet timestamps can refer to duplicated states. Combine measured
    # translation and rotation to resolve slow cars and uncertain intervals.
    v, w = .5*(v0+v1), .5*(w0+w1)
    dx, da = b[..., :3]-a[..., :3]-(v1-v0)/240, displacement-(w1-w0)/240
    speed = _dot(v, v)+200.**2*_dot(w, w)
    span = 120*(_dot(v, dx)+200.**2*_dot(w, da))/speed.clamp_min(1.)
    ticks = span.round()
    dt = ticks.clamp(2., 12.)[..., None]/120
    acceptable = ((speed > 125**2) & (ticks >= 2) & (ticks <= 12)
                  & ((span-ticks).abs() < .28) & ((dt[..., 0]-elapsed).abs() < .05)
                  & ((v1-v0).norm(dim=-1) < 1900.*dt[..., 0]+6)
                  & ((dx-v*dt).norm(dim=-1) < 4.5)
                  & ((da-w*dt).norm(dim=-1) < .002+.08*displacement.norm(dim=-1)))
    accel = _dot(axes, ((w1-w0)/dt).unsqueeze(-2))
    spin = _dot(axes, (w-(w1-w0)/(240*dt)).unsqueeze(-2))
    x, y, z = accel.unbind(-1)
    # Express local angular acceleration relative to passive spin damping.
    # The spin-dependent response at different stick magnitudes is learned
    # from the simulator, independently of the analytic solver's labels.
    p, q, r = spin.unbind(-1)
    scaled = torch.stack(((x+2.876*p)/12.46, (y+1.917*q)/9.108, (z+4.794*r)/38.35), -1)
    features = torch.cat((scaled, spin/5., dt*10., scaled.abs(), scaled.abs()*spin/5.), dim=-1)
    return features, acceptable & (scaled.abs() <= 1.3).all(-1)


def _transitions(n, seed, max_velocity=1150.):
    """Independent RocketSim free flights with random orientations and inputs."""
    from simulation import Simulation, _rotation, rs

    sim = Simulation(seed, 1, reference=True)
    car = sim._cars[0]
    rng = np.random.default_rng(seed)
    controls = rng.uniform(-1., 1., (n, 5))
    # Include often-held exact limits and neutral sticks.
    fixed = rng.random((n, 5)) < .24
    controls[fixed] = rng.integers(-1, 2, fixed.sum())
    intervals = rng.integers(3, 13, n)
    frames = np.zeros((n, 2, 13), dtype=np.float32)
    # A positive scalar part away from zero keeps matrix-to-quaternion
    # conversion well-conditioned even at the last high-spin tick.
    poses = rng.normal(size=(n, 4))
    poses[:, 3] = np.abs(poses[:, 3])+.9
    poses[:, :3] /= np.maximum(1., np.linalg.norm(poses[:, :3], axis=1, keepdims=True)/1.6)
    vel = rng.uniform(-max_velocity, max_velocity, (n, 3))
    spin = rng.uniform(-3., 3., (n, 3))
    boost = rng.random(n) < .5
    for i in range(n):
        car.set_state(rs.CarState(pos=rs.Vec(0., -1250., 850.), boost=60.,
                                  rot_mat=_rotation(poses[i]), vel=rs.Vec(*vel[i]),
                                  ang_vel=rs.Vec(*spin[i]), has_jumped=True,
                                  has_double_jumped=True, is_on_ground=False))
        car.set_controls(rs.CarControls(*controls[i], boost=bool(boost[i])))
        for j in (0, 1):
            if j:
                sim._arena.step(int(intervals[i]))
            state = car.get_state()
            f, r, u = state.rot_mat.as_tuple()
            qw = .5*max(1.e-8, 1+f[0]+r[1]+u[2])**.5
            frames[i, j] = (*state.pos.as_tuple(), *state.vel.as_tuple(),
                            (r[2]-u[1])/(4*qw), (u[0]-f[2])/(4*qw), (f[1]-r[0])/(4*qw),
                            qw, *state.ang_vel.as_tuple())
    # Include rounding and timestamp jitter, plus duplicate packet delays.
    frames[:, :, :6] = frames[:, :, :6].round(2)
    frames[:, :, 6:10] = frames[:, :, 6:10].round(5)
    frames[:, :, 10:13] = frames[:, :, 10:13].round(4)
    stamp = torch.tensor((intervals+rng.uniform(-4., 4., n)).clip(1)/120., dtype=torch.float32)
    return torch.from_numpy(frames), stamp, torch.tensor(controls[:, 2:], dtype=torch.float32)


def _synthetic(n, seed):
    packet, stamp, truth = _transitions(n, seed)
    x, valid = _features(packet[:, 0], packet[:, 1], stamp)
    valid &= (packet[..., 10:13].norm(dim=-1) < 5.2).all(1)
    return x[valid], truth[valid]


def _models():
    # The caller owns the training RNG and must get exactly the same stream
    # whether we fit, restore, or skip this teacher.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(72655)
        return nn.ModuleList(nn.Sequential(nn.Linear(13, 48), nn.SiLU(),
                                           nn.Linear(48, 48), nn.SiLU(),
                                           nn.Linear(48, 3)) for _ in range(3))


def _predict(models, x):
    estimates = torch.stack([net(x) for net in models], dim=0)
    mean = estimates.mean(0)
    # Refuse extrapolation near ambiguous, low-authority spin states.
    valid = (((estimates-mean).abs().amax(0) < .05) & (mean.abs() <= 1.08)
             & ((x[..., 3:6].abs() < .91) | (mean.abs() < .4)))
    return torch.where(valid, mean.clamp(-1., 1.), torch.nan)


class Inverse:
    """Fit once, then checkpoint only the compact ensemble and its validation."""

    def __init__(self, models, report, device):
        self.models = models.eval().requires_grad_(False).to(device)
        self.report = report
        self.enabled = (report["validation"] >= 1000 and min(report["accepted"]) >= 800
                        and max(report["mae"]) < .045 and max(report["p95"]) < .11)

    @staticmethod
    @torch.enable_grad()
    def fit(device):
        x, y = _synthetic(16384, 190377)
        val, truth = _synthetic(4096, 581235)
        models = _models()
        rng = torch.Generator(device="cpu").manual_seed(112881)
        optimizer = torch.optim.Adam(models.parameters(), lr=.004)
        for step in range(2200):
            if step == 1650:
                optimizer.param_groups[0]["lr"] = .001
            optimizer.zero_grad(set_to_none=True)
            for net in models:
                selection = torch.randint(len(x), (384,), generator=rng)
                loss = (net(x[selection])-y[selection]).square().mean()
                loss.backward()
            optimizer.step()
        with torch.no_grad():
            errors = (_predict(models, val)-truth).abs()
            report = dict(training=len(x), validation=len(truth),
                          accepted=errors.isfinite().sum(0).tolist(),
                          mae=errors.nanmean(0).tolist(),
                          p95=torch.nanquantile(errors, .95, dim=0).tolist())
        return Inverse(models, report, device)

    def state(self):
        return dict(version=1, models=self.models.state_dict(), report=self.report)

    @staticmethod
    def restore(state, device):
        if state["version"] != 1:
            raise ValueError("Unknown replay inverse model format")
        models = _models()
        models.load_state_dict(state["models"], strict=True)
        report = state["report"]
        if (any(not torch.isfinite(p).all() for p in models.parameters())
                or any(len(report[k]) != 3 or not all(isfinite(x) and x >= 0 for x in report[k])
                       for k in ("accepted", "mae", "p95"))):
            raise ValueError("Invalid replay inverse model")
        return Inverse(models, report, device)

    @torch.no_grad()
    def apply(self, rows, actions, *, masks=None):
        """Only fill missing air axes from distinct, unambiguous intervals."""
        if not self.enabled or len(rows) < 2:
            return actions
        n, count = actions.shape[:2]
        cars = rows[:, 16:].reshape(n, count, 21)
        if masks is None:
            linked = _links(rows)
            free = _flight_mask(rows, cars, _clear(rows, cars), linked)
        else:
            linked, free = masks
        change = (cars[1:, :, :13] != cars[:-1, :, :13]).any(-1) | ~linked
        index = torch.arange(1, n, device=rows.device)[:, None]
        end = torch.where(change, index, n-1).T.contiguous().flip(1).cummin(1).values.flip(1).T
        seat = torch.arange(count, device=rows.device)[None, :]
        blocked = (~free).cumsum(0, dtype=torch.int32)
        good = free[:-1] & (blocked[end, seat] == blocked[:-1]) & linked
        good[1:] &= change[:-1]
        good &= ((rows[end, 2] == rows[:-1, 2:3]) & (actions[:-1, :, 5] == 0)
                 & (rows[end, 4:7] == rows[:-1, None, 4:7]).all(-1))
        x, usable = _features(cars[:-1], cars[end, seat], rows[end, 0]-rows[:-1, :1])
        old = actions[:-1, :, 2:5]
        fill = old.isnan() & (good & usable)[..., None]
        result = actions.clone()
        result[:-1, :, 2:5] = torch.where(fill, _predict(self.models, x), old)
        return result
