"""Run short, matched multi-car alternatives on CUDA before checking them in RocketSim.

Ground play only. This model approximates contact, grip and rebound. It cannot
award PPO returns, qualify a controller or substitute for full match tests.
"""
from random import Random

import numpy as np
import torch

from neural_features import INPUTS, V4_WIDTH, V5_WIDTH
from neural_search import curvature, ground_actions, single_change

ROOTS, CHOICES, WORLDS, STEPS = 128, 6, 64, 24
BATCH = ROOTS * CHOICES * WORLDS
MAX_BATCHES = 5
DT = 1 / 15
SLOTS = (19, 38, 57, 76, 95, 114)


def eligible(rows):
    """Only team starts with a low ball and all active cars on the floor."""
    point = (rows[:, 19:22] + rows[:, 9:12]) * 5200
    ok = (np.isfinite(rows).all(1) & ~rows[:, V4_WIDTH:V5_WIDTH].any(1)
          & (rows[:, 3] == 0) & (rows[:, 8] == 0)
          & (rows[:, 34] > .02) & (np.abs(point[:, 0]) < 3650) & (np.abs(point[:, 1]) < 4630)
          & (point[:, 2] > 75) & (point[:, 2] < 140) & (abs(rows[:, 14]) < .035)
          & (np.linalg.norm(rows[:, 12:15], axis=1) < .55))
    for i in SLOTS:
        present = rows[:, i + 18] == 1
        if i in (57, 114):
            ok &= present == (rows[:, 57 + 18] == 1)
        else:
            ok &= present
        pos = rows[:, i:i+3] * 5200
        if i != 19:
            pos += rows[:, 19:22] * 5200
        ok &= ~present | ((rows[:, i+17] == 0) & (rows[:, i+16] == 1) & (rows[:, i+11] > .98)
                          & (pos[:, 2] > 7) & (pos[:, 2] < 40) & (abs(pos[:, 0]) < 3900)
                          & (abs(pos[:, 1]) < 4900) & (abs(pos[:, 0]) + abs(pos[:, 1]) < 7600))
    f = rows[:, 25:27]
    return ok & ((rows[:, 22:24] * f).sum(1) > .06) & (np.abs(
        f[:, 0] * rows[:, 23] - f[:, 1] * rows[:, 22]) < .1)


def noise(n, worlds, device):
    # Correlate the perturbations across alternatives. Different response
    # times and levels of aggression should not favor any first action.
    return torch.rand((4, n, 1, worlds, 6), device=device)


def _roles(eta, present):
    """First, supporting and last car by predicted arrival on each team."""
    pairs = eta.masked_fill(~present, 1e5).unflatten(-1, (2, 3))
    first = pairs.argmin(-1, keepdim=True)
    ids = torch.arange(3, device=eta.device)
    second = pairs.masked_fill(first == ids, 1e6).argmin(-1, keepdim=True)
    return (first == ids).flatten(-2), (second == ids).flatten(-2)


def _race(x, y, yaw, speed, bx, by):
    dx, dy = bx - x, by - y
    gap = (dx.square() + dy.square()).clamp_min(1.).sqrt()
    facing = (yaw.cos()*dx + yaw.sin()*dy) / gap
    return gap / (1100 + .33 * speed) + .35 * (1 - facing)


def simulate(rows, variation):
    """Return [start, action, world] scores. All state stays device resident."""
    n = len(rows)
    cars = rows[:, 19:133].reshape(n, 1, 1, 6, 19)
    me = cars[..., :1, :]
    index = torch.arange(6, device=rows.device)
    focal, ally = index == 0, index < 3
    d = ally.float()*2 - 1
    present = cars[..., 18] > 0
    x = (cars[..., 0] + (~focal)*me[..., 0])*5200
    y = (cars[..., 1] + (~focal)*me[..., 1])*5200
    yaw = torch.atan2(cars[..., 7], cars[..., 6])
    speed = (cars[..., 3:5] * cars[..., 6:8]).sum(-1).clamp(0, 1)*2300
    spin, tank = cars[..., 14]*6, cars[..., 15]*100
    initial = tank[..., :1]
    bx, by = rows[:, 9:11].T.reshape(2, n, 1, 1, 1).unbind()
    bx, by = bx*5200 + x[..., :1], by*5200 + y[..., :1]
    vx, vy = rows[:, 12:14].T.reshape(2, n, 1, 1, 1).unbind()
    vx, vy = vx*6000, vy*6000
    choice = torch.arange(CHOICES, device=rows.device).view(1, -1, 1, 1)
    turn, pursuit, push, fuel = variation.unbind()
    result = torch.zeros_like(bx)
    crowd = torch.zeros_like(bx)
    for tick in range(STEPS):
        # Every player reacts to the new ball and the rest of their team.
        # Some opponents cut rotation to challenge the ball early.
        if tick % 3 == 0:
            eta = _race(x, y, yaw, speed, bx, by)
            first, second = _roles(eta, present)
            challenge = first | ((~ally) & second & (push > .68))
        look = (.45 + .6*pursuit)*eta.clamp(0, 1.15)
        wing = torch.where(bx >= 0, -1250., 1250.)
        cover_x = torch.where(second, .32*bx + wing, .24*bx)
        depth = torch.where(second, 1500., 2900.)
        tx = torch.where(challenge, bx + vx*look, cover_x)
        ty = torch.where(challenge, by + vy*look, (by - depth*d).clamp(-4600., 4600.))
        dx, dy = tx - x, ty - y
        c, s = yaw.cos(), yaw.sin()
        angle = torch.atan2(c*dy - s*dx, c*dx + s*dy)
        steer = (angle * (2.7 + turn) - .18 * spin).clamp(-1, 1)
        boost = (angle.abs() < .24) & (speed < 2170) & (dx.square() + dy.square() > 900**2) & (fuel < .85)
        if tick < 3:
            steer = torch.where(focal, (choice // 2 - 1).float(), steer)
            boost = torch.where(focal, choice % 2 == 1, boost)
        spent = torch.minimum(tank, boost * (33.3*DT))
        tank = tank - spent
        accel = (1600 - 1.03*speed).clamp_min(0)
        coast = (~challenge) & (dx.square() + dy.square() < 550**2)
        speed = (speed + DT*torch.where(coast, -500., accel) + spent*(990/33.3)).clamp(0, 2300)
        spin = .48*spin + .52*steer*speed*curvature(speed)
        yaw = yaw + spin*DT
        ux, uy = speed*yaw.cos(), speed*yaw.sin()
        nx, ny = x + ux*DT, y + uy*DT
        x, y = nx.clamp(-3960., 3960.), ny.clamp(-4980., 4980.)
        speed = torch.where((x != nx) | (y != ny), speed*.65, speed)

        # Nearest swept car/ball encounter. A missing third car has no
        # influence on either a 2v2 collision or the race for possession.
        rx, ry = bx - nx + ux*DT, by - ny + uy*DT
        dvx, dvy = ux - vx, uy - vy
        # First intersection with the contact circle. At closest approach
        # the normal speed would be zero, making a hit depend on roundoff.
        a = (dvx.square() + dvy.square()).clamp_min(1.)
        b = rx*dvx + ry*dvy
        disc = b.square() - a*(rx.square() + ry.square() - 151**2)
        t = ((b - disc.clamp_min(0).sqrt()) / a).clamp_min(0.)
        hit = present & (b > 0) & (disc > 0) & (t <= DT)
        when, earliest = t.masked_fill(~hit, 1.).min(-1, keepdim=True)
        rx, ry = rx - t*dvx, ry - t*dvy
        distance = (rx.square() + ry.square()).clamp_min(1).sqrt()
        inward = (dvx*rx + dvy*ry) / distance
        impulse = torch.where(hit & (earliest == index), (1.5*inward + .22*speed)/distance, 0.)
        old_x, old_y = vx, vy
        vx = (vx + (impulse*rx).sum(-1, keepdim=True))*.998
        vy = (vy + (impulse*ry).sum(-1, keepdim=True))*.998
        scale = 6000 / (vx.square() + vy.square()).clamp_min(6000**2).sqrt()
        vx, vy = vx*scale, vy*scale
        before = when.clamp_max(DT)
        bx = bx + old_x*before + vx*(DT - before)
        by = by + old_y*before + vy*(DT - before)
        goal = (by.abs() > 5030) & (bx.abs() < 800)
        result = torch.where((result == 0) & goal, by.sign(), result)
        vx = torch.where(bx.abs() > 4000, -.65*vx, vx)
        vy = torch.where(by.abs() > 5030, -.65*vy, vy)
        bx, by = bx.clamp(-4000., 4000.), by.clamp(-5030., 5030.)
        near = (x - x[..., :1]).square() + (y - y[..., :1]).square() < 480**2
        crowd = crowd + (near & present & ally & ~focal).any(-1, keepdim=True).float()

    eta = _race(x, y, yaw, speed, bx, by).masked_fill(~present, 99.)
    own, other = eta.unflatten(-1, (2, 3)).amin(-1).split(1, -1)
    cover = ((y < by - 450) & (x.abs() < 2850) & present & ally).any(-1, keepdim=True)
    value = (by / 4900 + vy / 4800 + .32*(other - own).clamp(-1, 1)
             + .23*cover - .26*crowd/STEPS - .002*(initial - tank[..., :1]))
    return torch.where(result != 0, 5*result, value).squeeze(-1)


def _rank(scores, baseline):
    """Compare each action to the actor in the same perturbed worlds."""
    reference = scores.gather(1, baseline[:, None, None].expand(-1, 1, scores.size(-1)))
    gain = scores - reference
    # Fixed indices let the CUDA graph compute the interpolated lower quartile
    # without torch.quantile synchronizing the stream to check its arguments.
    worlds = scores.size(-1)
    lower, remainder = divmod(worlds - 1, 4)
    ordered = gain.sort(dim=-1).values
    quartile = torch.lerp(ordered[..., lower], ordered[..., lower + int(remainder > 0)], remainder / 4)
    robust = .65 * gain.mean(-1) + .35 * quartile
    reliable = (gain > .01).sum(-1) >= .62 * worlds
    reliable &= single_change(torch.arange(CHOICES, device=scores.device), baseline[:, None])
    valid = torch.isfinite(scores).all(dim=(-2, -1))
    margin, choices = robust.masked_fill(~(reliable & valid[:, None]), -torch.inf).max(-1)
    return torch.stack((margin, choices), dim=-1)


class TeamSearch:
    """Replay the same physics graph with fresh states and paired noise each time."""
    def __init__(self):
        self.stream = torch.cuda.Stream()
        self.graph = torch.cuda.CUDAGraph()
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True, blocking=True)
        self.input = torch.zeros((ROOTS, INPUTS), device="cuda")
        self.baseline = torch.zeros(ROOTS, dtype=torch.long, device="cuda")
        # Stage all starts before launching. Each replay reuses the same
        # device inputs, so host slices must survive until the final event.
        capacity = MAX_BATCHES * ROOTS
        self.host_rows = torch.empty((capacity, INPUTS), pin_memory=True)
        self.host_actions = torch.empty(capacity, dtype=torch.long, pin_memory=True)
        self.results = torch.empty((capacity, 2), device="cuda")
        self.host_results = torch.empty((capacity, 2), pin_memory=True)
        self.host_scores = torch.empty((ROOTS, CHOICES, WORLDS), pin_memory=True)
        self.output = None
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.run()
        self.stream.synchronize()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.scores, self.ranked = self.run()
        self.ms = 0.

    def run(self):
        scores = simulate(self.input, noise(ROOTS, WORLDS, self.input.device))
        return scores, _rank(scores, self.baseline)

    def begin(self, rows, baseline=None):
        if self.output is not None:
            raise RuntimeError("Previous team search has not finished")
        count = len(rows)
        if not (ROOTS <= count <= MAX_BATCHES * ROOTS and count % ROOTS == 0
                and rows.shape == (count, INPUTS)):
            raise ValueError("Expected complete team search batches")
        if baseline is None:
            if count != ROOTS:
                raise ValueError("Raw scores require a single diagnostic batch")
        else:
            if (baseline.shape != (count,) or baseline.dtype.kind not in "iu"
                    or baseline.min() < 0 or baseline.max() >= CHOICES):
                raise ValueError("Expected one valid baseline action per start")
            np.copyto(self.host_actions[:count].numpy(), baseline)
        np.copyto(self.host_rows[:count].numpy(), rows)
        self.batches = count // ROOTS
        with torch.cuda.stream(self.stream):
            self.start.record()
            for offset in range(0, count, ROOTS):
                group = slice(offset, offset + ROOTS)
                self.input.copy_(self.host_rows[group], non_blocking=True)
                if baseline is not None:
                    self.baseline.copy_(self.host_actions[group], non_blocking=True)
                self.graph.replay()
                # Retain each start's own margin and action before replay
                # overwrites the graph outputs. Download the results once.
                if baseline is not None:
                    self.results[group].copy_(self.ranked)
            if baseline is None:
                self.output = self.host_scores.copy_(self.scores, non_blocking=True)
            else:
                self.output = self.host_results[:count].copy_(self.results[:count], non_blocking=True)
            self.end.record()

    def finish(self):
        if self.output is None:
            raise RuntimeError("No team search in progress")
        self.end.synchronize()
        self.ms = self.start.elapsed_time(self.end) / self.batches
        result = self.output.numpy().copy()
        self.output = None
        return result


def select(rows, scores, baseline, verifier, limit=4):
    """Require a robust paired advantage and a separate full-physics win."""
    ranked = _rank(torch.as_tensor(scores), torch.as_tensor(baseline, dtype=torch.long))
    return _verify(rows, ranked.numpy(), baseline, verifier, limit)


def _verify(rows, ranked, baseline, verifier, limit=4):
    margin, choices = ranked.T
    tested = set()
    x, y = [], []
    for i in np.argsort(-margin):
        if len(tested) >= limit:
            break
        if not np.isfinite(margin[i]) or margin[i] < .04:
            continue
        key = rows[i, 9:26].tobytes()
        if key in tested:
            continue
        tested.add(key)
        proposal, current = int(choices[i]), int(baseline[i])
        steer, boost = divmod(proposal, 2)
        if not verifier.verify(rows[i], (steer - 1, bool(boost)),
                               (current // 2 - 1, bool(current % 2))):
            continue
        labels = [-1] * 8
        if steer != current // 2:
            labels[1] = steer
        if boost != current % 2:
            labels[6] = boost
        x.append(rows[i])
        y.append(labels)
    if x:
        return np.stack(x), np.asarray(y, dtype=np.int64)


def _starts(x, actions, batches, rng):
    """Interleave both modes, preferring different plays over repeated starts."""
    valid = ground_actions(actions)
    groups = [np.flatnonzero(valid & (x[:, 4] == f)).tolist() for f in (.5, 1.)]
    # Replays are sampled with replacement. Do not spend extra batches on
    # copies of one play, even if its history or clock fields differ.
    ids, seen = [], set()
    while (groups[0] or groups[1]) and len(ids) < ROOTS * batches:
        for group in groups:
            while group and len(ids) < ROOTS * batches:
                i = group.pop()
                key = x[i, 9:26].tobytes()
                if key not in seen:
                    seen.add(key)
                    ids.append(i)
                    break
    if len(ids) < ROOTS // 4:
        return []
    if len(ids) < ROOTS:
        # The first graph can run during warmup. Duplicate starts have
        # independent perturbations but only one vote during verification.
        return ids + rng.choices(ids, k=ROOTS - len(ids))
    return ids[:len(ids) // ROOTS * ROOTS]


class TeamPractice:
    """Reuse a bounded training-only pool. No access to qualification starts."""
    def __init__(self):
        from neural_team_verify import TeamVerifier
        self.check = TeamVerifier()
        self.search = TeamSearch()
        self.rng = Random()
        self.bank = {2: np.empty((0, INPUTS), np.float32), 3: np.empty((0, INPUTS), np.float32)}
        self.rows = None
        self.batches = 1
        self.budget = None

    def adapt(self, window, ground_ms, wait_ms):
        """Allocate leftover worker time, keeping the full ground search first."""
        if self.rows is None or self.search.ms <= 0:
            self.batches = 1
            return
        # The first rollout includes worker startup and graph capture.
        # Smooth normal variation, cap outliers and back off on GPU stalls.
        spare = max(0., min(80., window - ground_ms - 3.))
        self.budget = spare if self.budget is None else .65 * self.budget + .35 * spare
        room = int(self.budget / max(1., self.search.ms))
        if wait_ms > 8.:
            room = min(room, self.batches - 1)
        self.batches = max(1, min(MAX_BATCHES, self.batches + 1, room))

    def remember(self, rows):
        valid = rows[eligible(rows)]
        for size in (2, 3):
            fresh = valid[valid[:, 4] == (size - 1) / 2]
            if len(fresh):
                self.bank[size] = np.concatenate((self.bank[size], fresh))[-2048:].copy()

    @torch.inference_mode()
    def begin(self, actor, data):
        self.rows = None
        clips = data.sample(512, self.rng, held=False)
        if clips is not None:
            self.remember(clips[0])
        # One inference pass for every candidate. Keep the two modes equally
        # represented while both have distinct eligible starts remaining.
        pool = []
        for bank in self.bank.values():
            if len(bank):
                n = min(len(bank), ROOTS * (self.batches + 1))
                pool.append(bank[self.rng.sample(range(len(bank)), n)])
        if not pool:
            return
        x = np.concatenate(pool)
        actions = actor.action_logits(torch.as_tensor(x, device="cuda")).argmax(-1).cpu().numpy()
        ids = _starts(x, actions, self.batches, self.rng)
        if not ids:
            return
        self.rows = x[ids]
        self.baseline = 2*actions[ids, 1] + actions[ids, 6]
        self.search.begin(self.rows, self.baseline)

    def finish(self):
        if self.rows is None:
            return None, 0
        batches = len(self.rows) // ROOTS
        verified = _verify(self.rows, self.search.finish(), self.baseline, self.check,
                           limit=4 if batches == 1 else 8)
        return verified, batches * BATCH


def metrics(counts, team):
    return dict(active=team is not None and team.rows is not None,
                worlds=counts["team_worlds"], steps=counts["team_gpu_steps"],
                lessons=counts["team_lessons"], batchSize=BATCH,
                horizonMs=round(STEPS * DT * 1000),
                batchesThisGeneration=len(team.rows) // ROOTS if team and team.rows is not None else 0,
                elapsedMs=round(team.search.ms * (len(team.rows) // ROOTS), 2)
                if team and team.rows is not None else 0.)
