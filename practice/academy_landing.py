"""Learn air control and compare landing routes in moving traffic."""
from dataclasses import dataclass
from math import pi

import numpy as np
import torch
from torch import nn

from academy_feedback import requirements
from neural_features import LEGACY_WIDTH, OBJECTIVES


FAMILY, TASK = OBJECTIVES["recovery"]


def _angles(states):
    # Local pitch, angle to horizontal momentum and roll, with their rates.
    x = states[:, LEGACY_WIDTH:]
    angle = x[:, [13, 12, 14]] * np.array([pi/2, pi, pi])
    rate = np.column_stack((x[:, 15], states[:, 33], x[:, 16])) * 6
    return np.stack((angle, rate), axis=-1)


def _descent(states, height):
    z, vz = states[:, 21]*5200, states[:, 24]*2300
    return (vz + np.sqrt(vz**2 + 1300*np.maximum(0., z-height))) / 650.


def _flight(states):
    """Project a possible crossing of the ball's lane using current motion alone."""
    z = states[:, 21]*5200
    t = _descent(states, 160.)
    offset = states[:, 9:11]*5200
    relative = states[:, 12:14]*6000 - states[:, 22:24]*2300
    delta = offset + relative*t[:, None]
    forward = states[:, 25:27]
    ahead = (forward * offset).sum(axis=1)
    gap = np.hypot(delta[:, 0], delta[:, 1])
    pitch = np.abs(states[:, LEGACY_WIDTH+13])*pi/2
    roll = np.abs(states[:, LEGACY_WIDTH+14])*pi
    spin = np.hypot(states[:, 31], states[:, 32])*6
    return np.column_stack((t, z/600, ahead/1000, gap/300, delta/300, roll*3, pitch*3,
                            spin/2, states[:, 34], states[:, 30])).clip(-2., 2.)


def _traffic(states):
    """Estimate traffic at touchdown in the frame of the car's momentum."""
    t = _descent(states, 17.)
    velocity = states[:, 22:24]*2300
    direction = velocity / np.maximum(1., np.linalg.norm(velocity, axis=1, keepdims=True))
    landing = velocity*t[:, None]
    ball = states[:, 9:11]*5200 + states[:, 12:14]*6000*t[:, None]
    delta = ball - landing
    ball_risk = np.exp(-np.square(np.linalg.norm(delta, axis=1)/650))

    # Two teammates and three rivals. Project a possible challenge toward the
    # moving ball, including the run beyond it. No access to opponent commands.
    cars = states[:, 38:133].reshape(len(states), 5, 19)
    pos = cars[:, :, :2]*5200
    aim = ball[:, None] - pos
    aim /= np.maximum(1., np.linalg.norm(aim, axis=2, keepdims=True))
    closing = (cars[:, :, 3:5]*2300*aim).sum(axis=2).clip(0., 2300.)
    accelerating = np.minimum(t[:, None], (2300.-closing)/1500.)
    travel = 2300.*t[:, None] - (2300.-closing)*accelerating + 750.*accelerating**2
    crossing = pos + aim*travel[:, :, None] - landing[:, None]
    active = (cars[:, :, 18] > 0) & (cars[:, :, 17] == 0)
    car_risk = np.where(active, np.exp(-np.square(np.linalg.norm(crossing, axis=2)/750)), 0.)
    risk = np.maximum(ball_risk, car_risk.max(axis=1))

    # Carry an existing turn through when both sides offer similar room.
    lateral = np.column_stack((-direction[:, 1], direction[:, 0]))
    side = (delta*lateral).sum(axis=1)
    traffic = (crossing*lateral[:, None]).sum(axis=2)
    bias = side + .15*(traffic*car_risk).sum(axis=1) - 85*states[:, 33]*6
    return t, risk, np.where(bias < 0, 1., -1.)


@dataclass
class Routes:
    """Keep the side chosen at takeoff attached to the original arena."""
    turns: np.ndarray
    groups: np.ndarray
    gains: np.ndarray

    def steer(self, states, actions, indices, tick):
        turns = self.turns[indices]
        active = (turns != 0) & (states[:, 35] == 0)
        if not active.any():
            return
        # Stop accelerating before the wheels have to settle. The normal
        # learned damping then aligns the nose with the new landing velocity.
        actions[active, 6] = 0
        angles = _angles(states)
        roll, rate = angles[:, 2].T
        actions[active & (np.abs(roll) < .08) & (np.abs(rate) < .8), 4] = 1.
        if tick >= 11:
            return
        turn = active & (_descent(states, 160.) > .60)
        if not turn.any():
            return
        # Steer across the flight path even when falling upside down.
        # Convert horizontal and vertical demands to the car's rotating axes.
        angles[:, 1, 0] += 1.6*turns
        vertical, horizontal = (angles*self.gains).sum(axis=2).clip(-1., 1.)[:, :2].T
        c, s = np.cos(roll), np.sin(roll)
        axes = np.column_stack((s*horizontal + c*vertical, c*horizontal - s*vertical))
        actions[turn, 2:4] = 1. + axes[turn].clip(-1., 1.)
        actions[turn, 6] = tick >= 2


def plan_routes(actor, states, *, alternate=False):
    """Both local and GPU-batched policies plan from their first observation."""
    pilot = getattr(actor, "actor", actor)
    landing = getattr(pilot, "landing", None)
    if not isinstance(landing, Landing):
        return None
    eligible = ((states[:, FAMILY] > 0) & (states[:, TASK] > 0)
                & (states[:, 35] == 0) & (states[:, 34] > 0))
    if not eligible.any():
        return None
    gains = landing.gains.cpu().numpy()
    if not gains.any(axis=1).all():
        return None
    t, risk, side = _traffic(states)
    # Short descents need immediate leveling. Very long burns risk the
    # walls and consume the time needed for an uninterrupted exit.
    eligible &= (t > 1.05) & (t < 2.38)
    groups = np.searchsorted([.14, .28, .50, .75], risk) + 5*np.searchsorted([1.5, 2.], t)
    wins = landing.route_wins.cpu().numpy()[groups]
    margin = wins[:, 1] - wins[:, 0]
    # A single lucky bounce cannot overturn the geometric preference.
    divert = np.where(np.abs(margin) >= 4, margin > 0, risk > .28)
    return Routes(np.where(eligible & (divert != alternate), side, 0.),
                  np.where(eligible, groups, -1), gains)


class Landing(nn.Module):
    """Learn air-axis response and when a burn improves the landing trajectory."""

    def __init__(self):
        super().__init__()
        # Constructing missing weights for a legacy model must not change
        # initialization of any other part of the policy.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(534)
            self.boost = nn.Sequential(nn.Linear(11, 24), nn.SiLU(), nn.Linear(24, 16),
                                       nn.SiLU(), nn.Linear(16, 1))
        self.register_buffer("moments", torch.zeros(3, 3, 3, dtype=torch.float64))
        self.register_buffer("gains", torch.zeros(3, 2, dtype=torch.float64))
        self.register_buffer("evidence", torch.zeros(3, dtype=torch.long))
        self.register_buffer("route_wins", torch.zeros(15, 2, dtype=torch.long))

    def compare(self, trials, skill, stage):
        """Only a decisive paired practice result can change the preference."""
        votes = np.zeros((15, 2), dtype=np.int64)
        for trial in trials:
            if "route_test" not in trial:
                continue
            group, diverted, alternative = trial.pop("route_test")
            def passed(row):
                return row["success"] and all(requirements(
                    skill, stage, row["error"], row["seconds"], row["efficiency"], row["stability"]).values())
            original, other = passed(trial), passed(alternative)
            if original != other:
                votes[group, int(diverted if original else not diverted)] += 1
        if votes.any():
            self.route_wins.add_(torch.as_tensor(votes, device=self.route_wins.device))

    def fit(self, demos, skill, stage, optimizer):
        """Only new demonstrations passing every current requirement can teach."""
        verified = [r for r in demos if r["success"] and all(requirements(
            skill, stage, r["error"], r["seconds"], r["efficiency"], r["stability"]).values())]
        if not verified:
            return
        states = np.concatenate([r["states"] for r in verified])
        actions = np.concatenate([r["actions"] for r in verified])
        mask = (states[:, FAMILY] > 0) & (states[:, TASK] > 0) & (states[:, 35] == 0)
        if not mask.any():
            return
        states, actions = states[mask], actions[mask]
        # Fit the unsaturated response. A full stick gives a bound on the
        # requested correction but conceals how far beyond it the target was.
        moments = self.moments.cpu().numpy() * .98
        gains = self.gains.cpu().numpy().copy()
        for i, design in enumerate(_angles(states).transpose(1, 0, 2)):
            target = actions[:, i+2] - 1.
            usable = (np.abs(target) > .005) & (np.abs(target) < .98)
            rows = np.column_stack((design[usable], target[usable]))
            moments[i] += rows.T @ rows
            if len(rows) and np.linalg.eigvalsh(moments[i, :2, :2])[0] > .1:
                gains[i] = np.linalg.solve(moments[i, :2, :2] + .01*np.eye(2), moments[i, :2, 2])
        self.moments.copy_(torch.from_numpy(moments))
        self.gains.copy_(torch.from_numpy(gains))

        device = self.evidence.device
        inputs = torch.as_tensor(_flight(states), device=device, dtype=torch.float32)
        targets = torch.as_tensor(actions[:, 6:7], device=device, dtype=torch.float32)
        # Short avoidance burns are rare compared with the coasting frames.
        weight = targets.new_tensor(4.)
        for _ in range(12):
            loss = nn.functional.binary_cross_entropy_with_logits(self.boost(inputs), targets, pos_weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        positives = int(actions[:, 6].sum())
        self.evidence.add_(self.evidence.new_tensor([len(verified), positives, len(actions)-positives]))

    @torch.inference_mode()
    def apply_to(self, states, choices):
        # Called on the frozen CPU copy after local or batched GPU prediction.
        selected = (states[:, FAMILY] > 0) & (states[:, TASK] > 0) & (states[:, 35] == 0)
        if not selected.any():
            return choices
        rows = states[selected]
        result = choices.astype(np.float32, copy=True)
        gains = self.gains.numpy()
        angles = _angles(rows)
        response = (angles * gains).sum(axis=2).clip(-1., 1.)
        # Coast at level roll instead of chasing a tiny residual through zero.
        level = (np.abs(angles[:, 2, 0]) < .03) & (np.abs(angles[:, 2, 1]) < .45)
        response[level, 2] = 0.
        for axis in range(3):
            if gains[axis].any():
                result[selected, axis+2] = 1. + response[:, axis]
        flights, burns, coast = self.evidence.tolist()
        if flights >= 240 and min(burns, coast) >= 32:
            result[selected, 6] = (self.boost(torch.from_numpy(_flight(rows))).numpy()[:, 0] > 0)
        return result
