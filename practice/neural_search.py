"""Short, batched ground approaches. Only RocketSim can verify a training target."""
import numpy as np
import torch

from neural_features import INPUTS, V4_WIDTH, V5_WIDTH


# One decision (left/straight/right, with/without boost), followed by
# randomized feedback controllers in matched, slightly different worlds.
ROOTS, CHOICES, PLANS, WORLDS = 96, 6, 256, 16
STEPS = 18
PATHS = ROOTS * CHOICES * PLANS * WORLDS


def ground_actions(actions):
    """Both searches and the physics rechecks assume forward drive without jumps or slides."""
    return (actions[:, 0] == 2) & (actions[:, 5] == 0) & (actions[:, 7] == 0)


def single_change(choices, baseline):
    """A paired result can attribute a gain to one changed input, not two independent labels."""
    return ((choices // 2) != (baseline // 2)) ^ ((choices % 2) != (baseline % 2))


def eligible(x):
    """Only uncontested, flat, forward approaches to a low rolling ball."""
    car = x[:, 19:22] * 5200
    delta = x[:, 9:12] * 5200
    ball = car + delta
    velocity = x[:, 12:15] * 6000
    end = ball + velocity * (STEPS / 15)
    forward = x[:, 25:27]
    speed = (forward * x[:, 22:24]).sum(1) * 2300
    slip = (forward[:, 0] * x[:, 23] - forward[:, 1] * x[:, 22]) * 2300
    gap = np.linalg.norm(delta[:, :2], axis=1)
    # Approach search cannot decide whether a drill asks for a fake,
    # a delayed touch or a pad route. Only teach unprompted decisions.
    good = (np.isfinite(x).all(1) & ~x[:, V4_WIDTH:V5_WIDTH].any(1) & (x[:, 3] == 0) & (x[:, 8] == 0) &
            (x[:, 35] == 1) & (x[:, 36] == 0) & (x[:, 37] == 1) & (x[:, 30] > .985) &
            (car[:, 2] > 7) & (car[:, 2] < 40) & (abs(x[:, 24]) < .06) &
            (abs(slip) < 190) & (abs(x[:, 33]) < .5) & (speed > 120) &
            (ball[:, 2] < 122) & (ball[:, 2] > 75) & (abs(velocity[:, 2]) < 120) &
            (gap > 320) & (gap < 2550) & (delta[:, 1] > .34 * gap) &
            ((forward * delta[:, :2]).sum(1) > .53 * gap) & (end[:, 1] > car[:, 1] - 100))
    for obj in (car, ball, end):
        good &= (abs(obj[:, 0]) < 3350) & (abs(obj[:, 1]) < 4250)
    # A solo ground model cannot score a race or a teammate's rotation.
    # Require clear space around both the ball and our approach lane.
    for i in (38, 57, 76, 95, 114):
        offset = x[:, i:i+2] * 5200
        other = offset - delta[:, :2]
        future = other + .65 * (x[:, i+3:i+5] * 2300 - velocity[:, :2])
        absent = (x[:, i+18] == 0) | (x[:, i+17] == 1)
        good &= absent | ((np.linalg.norm(other, axis=1) > gap + 300) &
                          (np.linalg.norm(future, axis=1) > 750) &
                          (np.linalg.norm(offset, axis=1) > 450))
    return good


def parameters(rows):
    """Fixed-size tensors with no player identities or future information."""
    b = len(rows)
    state = torch.empty((b, 10), dtype=rows.dtype, device=rows.device)
    state[:, :2] = rows[:, 9:11] * 5200
    state[:, 2:4] = rows[:, 12:14] * 6000
    state[:, 4] = torch.atan2(rows[:, 26], rows[:, 25])
    state[:, 5] = (rows[:, 22:24] * rows[:, 25:27]).sum(1) * 2300
    state[:, 6] = rows[:, 33] * 6
    state[:, 7] = rows[:, 34] * 100
    state[:, 8:10] = rows[:, 19:21] * 5200
    return state


def curvature(speed):
    """Smoothly decrease steering curvature as speed increases (field units/s)."""
    curve = .0069 - 5.84e-6 * speed.clamp(max=500)
    curve = curve - 3.26e-6 * (speed - 500).clamp(0, 500) - 1.94e-6 * (speed - 1000).clamp(0, 500)
    return curve - 1.1e-6 * (speed - 1500).clamp(0, 250) - .53e-6 * (speed - 1750).clamp_min(0)


def randomize(n, plans, worlds, device):
    # All six first decisions face identical continuations and perturbations.
    tails = torch.rand((7, n, 1, plans, 1), device=device)
    noise = torch.rand((6, n, 1, 1, worlds), device=device) * 2 - 1
    return tails, noise


def evaluate(state, tails, noise):
    """Approximate ground travel to first contact, in team-relative field units.

    World perturbations model small variations in grip, acceleration, ball
    movement and the effective contact radius. The result is a proposal only.
    """
    n = state.size(0)
    dx, dy, vx, vy, yaw, speed, omega, fuel, cx, cy = state.T.reshape(10, n, 1, 1, 1).unbind()
    grip, thrust, drift_x, drift_y, drag, radius = noise.unbind()
    aim, lead, turn, burn, delay, correction, ease = tails.unbind()
    vx = vx + drift_x * 35
    vy = vy + drift_y * 35
    steer0 = (torch.arange(6, device=state.device) // 2 - 1).view(1, 6, 1, 1)
    boost0 = (torch.arange(6, device=state.device) % 2 == 1).view(1, 6, 1, 1)
    radius = 128 + 12 * radius
    dt = 1 / 15
    # All offsets are relative to the starting car.
    px, py = torch.zeros_like(dx), torch.zeros_like(dy)
    initial = fuel
    best = torch.full_like(dx, -10.)
    live = torch.ones_like(dx, dtype=torch.bool)
    for step in range(STEPS):
        if step == 0:
            steer, boost = steer0, boost0
        else:
            # Sample different lead times, shot angles and boost schedules.
            # Recompute the pursuit error on each simulated trajectory.
            gap = (dx.square() + dy.square()).sqrt().clamp_min(1)
            look = (gap / (speed + 360)).clamp(max=1.) * (.4 + lead)
            offset = (aim - .5) * 260 * (gap / 900).clamp(max=1.)
            tx = dx + vx * look + offset
            ty = dy + vy * look
            error = (yaw.cos() * ty - yaw.sin() * tx) / gap
            steer = (error * (2.4 + turn * 3.6) - omega * (.08 + correction * .23)).clamp(-1, 1)
            boost = (error.abs() < .09 + burn * .45) & (step >= delay * 5) & (speed < 2180)
        # Forward acceleration falls to zero at cruising speed. Turning
        # becomes wider at high speed. Clamp fuel before applying boost.
        spend = torch.minimum(fuel, boost * (33.3 * dt))
        fuel = fuel - spend
        drive = ((1600 - 1.03 * speed).clamp_min(0) * dt * (1 + .08 * thrust))
        drive = torch.minimum(drive, (1410 - speed).clamp_min(0))
        coast = (step > 0) & (speed > 1150 + 1100 * ease) & (steer.abs() > .5) & (spend == 0)
        speed = (speed + drive + spend * (990 / 33.3) - coast * (525 * dt)).clamp(0, 2300)
        omega = .48 * omega + .52 * steer * speed * curvature(speed) * (1 + .10 * grip)
        yaw = yaw + omega * dt
        ux, uy = yaw.cos(), yaw.sin()
        mx, my = ux * speed * dt, uy * speed * dt
        px, py = px + mx, py + my
        vx, vy = vx * (1 - (.03 + .015 * drag) * dt), vy * (1 - (.03 + .015 * drag) * dt)
        dx, dy = dx + vx * dt - mx, dy + vy * dt - my
        gap = (dx.square() + dy.square()).sqrt().clamp_min(1)
        ahead = (dx * ux + dy * uy) / gap
        valid = live & ((cx + px).abs() < 3800) & ((cy + py).abs() < 4650)
        hit = (gap <= radius) & (ahead > .36) & (dy > 0)
        progress = .6 * uy + .4 * dy / gap
        contact = 2. + progress + ahead * .3 + speed / 4000 - (step + 1) * dt * .75
        miss = -(gap / 700).clamp(max=5.) + .08 * ahead
        score = torch.where(hit, contact, miss) - .006 * (initial - fuel)
        best = torch.where(valid, torch.maximum(score, best), best)
        live = valid & (gap > radius)
    # Rank continuations by performance across perturbed worlds. A single
    # lucky contact should not decide the target.
    mean = best.mean(-1)
    robust = .75 * mean + .25 * best.amin(-1)
    return robust.topk(min(8, robust.size(-1)), dim=-1).values.mean(-1)


class Search:
    """Replay a fixed CUDA graph on a separate stream during CPU rollouts."""
    def __init__(self):
        self.stream = torch.cuda.Stream()
        self.graph = torch.cuda.CUDAGraph()
        self.start = torch.cuda.Event(enable_timing=True)
        # Let Windows schedule a field worker while the CUDA owner waits.
        self.end = torch.cuda.Event(enable_timing=True, blocking=True)
        self.input = torch.zeros((ROOTS, INPUTS), device="cuda")
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.run()
        self.stream.synchronize()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.scores = self.run()
        self.ms = 0.
        self.rounds = 1

    def run(self):
        params = parameters(self.input)
        return evaluate(params, *randomize(ROOTS, PLANS, WORLDS, self.input.device))

    def begin(self, x, budget):
        # Keep the search within the previous CPU collection window, growing
        # gradually. Each replay draws new plans and perturbed conditions.
        if self.ms:
            self.rounds = max(1, min(12, self.rounds + 1, int(budget / max(self.ms, .1))))
        with torch.cuda.stream(self.stream):
            self.input.copy_(torch.from_numpy(x))
            self.start.record()
            self.graph.replay()
            self.total = self.scores.clone()
            for _ in range(self.rounds - 1):
                self.graph.replay()
                self.total.add_(self.scores)
            self.end.record()

    def finish(self):
        self.end.synchronize()
        self.ms = self.start.elapsed_time(self.end) / self.rounds
        return self.total.cpu().numpy() / self.rounds
