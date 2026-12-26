"""Learn a continuous ground turn for double-jump shots from verified practice."""
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, remainder, tau

import numpy as np
import RocketSim as rs
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from neural_features import OBJECTIVES
from simulation import _init_field


FAMILY, TASK = OBJECTIVES["double_jump"]
HORIZON = 17  # One 15 Hz action at a time through the 1.1 s shot window.
FEATURES = 10


def _design(x):
    """Mirror left/right approaches and lead a moving ball in attack coordinates."""
    dx, dy = x[9:11] * 5200.
    vx, vy = x[12:14] * 6000.
    speed = x[23] * 2300.
    eta = max(0., dy - 150.) / max(1., speed - vy)
    lateral = (dx + eta * vx) / 250.
    angle = atan2(x[19]*5200. + dx + eta*vx, 5120. - x[20]*5200. - dy - eta*vy)
    return np.array([lateral, vx/200., angle, lateral*(dy-820.)/100.,
                     lateral*(speed-1000.)/100., lateral*abs(lateral), lateral**3,
                     vx/200.*abs(lateral), angle*abs(lateral), angle*(dy-820.)/100.])


@lru_cache(maxsize=1)
def _field():
    # Only the empty forecast arena is reused within a worker. No contact,
    # suspension history or controls carry over to a subsequent approach.
    _init_field()
    return rs.Arena(rs.GameMode.SOCCAR)


def _forecast(x, run, motion, initial):
    """Project the learner's turn from a single observation, before takeoff.

    This arena has no access to the real field, seeds, other cars' future
    controls, instructor or grader. The learned jump pattern projects how
    long the turn can continue before the wheels leave the ground.
    """
    arena = _field()
    pos = x[19:22]*5200.
    car_state = rs.CarState(pos=rs.Vec(*pos), vel=rs.Vec(*(x[22:25]*2300.)),
                            rot_mat=rs.Angle(yaw=atan2(x[26], x[25])).as_rot_mat(),
                            boost=float(x[34]*100.), is_on_ground=True, wheels_with_contact=(True,)*4)
    ball_state = rs.BallState(pos=rs.Vec(*(pos + x[9:12]*5200.)), vel=rs.Vec(*(x[12:15]*6000.)),
                              ang_vel=rs.Vec(*(x[15:18]*6.)))
    def impact(turn):
        car = arena.add_car(0)
        try:
            car.set_state(car_state)
            arena.ball.set_state(ball_state)
            for i, (throttle, jump) in enumerate(motion):
                car.set_controls(rs.CarControls(throttle=float(throttle), steer=turn if i < run else 0.,
                                                jump=bool(jump)))
                arena.step(8)
                state = car.get_state()
                if state.ball_hit_info.is_valid:
                    ball = arena.ball.get_state()
                    if ball.vel.y <= 0 or not state.has_double_jumped or state.has_flipped:
                        return None
                    goal = atan2(5120. - ball.pos.y, -ball.pos.x)
                    return remainder(atan2(ball.vel.y, ball.vel.x) - goal, tau)
        finally:
            arena.remove_car(car)

    # Estimate the local change in shot angle per unit of steering. Hard
    # contacts can be discontinuous, so retain the best actual prediction.
    turn, best, error = initial, initial, float("inf")
    previous = None
    for _ in range(5):
        miss = impact(turn)
        if miss is None:
            break
        if abs(miss) < error:
            best, error = turn, abs(miss)
        if error < .006:
            break
        slope = (miss - previous[1]) / (turn - previous[0]) if previous else -2.
        delta = -miss / slope if slope < -.1 else .4*miss
        correction = min(1., max(-1., turn + min(.15, max(-.15, delta))))
        if abs(correction - turn) < 1.e-5:
            break
        previous = turn, miss
        turn = correction
    return best, error


@dataclass
class Approach:
    ticks: np.ndarray
    steer: np.ndarray
    throttle: np.ndarray

    def apply(self, states, actions, indices, tick):
        # The neural policy still has to request both jumps. Hold off an
        # early takeoff only until the predicted ground turn is complete.
        active = ((self.ticks[indices] > 0) & (states[:, FAMILY] > 0) & (states[:, TASK] > 0)
                  & (states[:, 35] > 0) & (states[:, 8] == 0) & (states[:, 10] > 0))
        turning = tick < self.ticks[indices]
        steer = np.where(turning, self.steer[indices], 0.)
        actions[active, 1] = 1. + steer[active]
        if tick < HORIZON:
            pending = active & turning
            actions[pending, 0] = 1. + self.throttle[indices, tick][pending]
            actions[pending, 5] = 0.


class JumpAim(nn.Module):
    """Fit separate steering responses for distinct demonstrated takeoff timings."""

    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros(HORIZON, dtype=torch.long))
        self.register_buffer("near", torch.full((HORIZON,), 1.e4))
        self.register_buffer("far", torch.zeros(HORIZON))
        self.register_buffer("moments", torch.zeros(HORIZON, FEATURES+1, FEATURES+1, dtype=torch.float64))
        self.register_buffer("weights", torch.zeros(HORIZON, FEATURES, dtype=torch.float64))
        self.register_buffer("motion", torch.zeros(HORIZON, HORIZON, 3))

    def fit(self, demos, skill, stage):
        groups = {}
        for row in demos:
            if (not row["success"] or not direct_instructor(row, allow_missing=True)
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x, a = row["states"][0], row["actions"]
            if not (x[FAMILY] and x[TASK] and x[35]) or len(a) > HORIZON:
                continue
            presses = np.flatnonzero(np.diff(a[:, 5], prepend=0.) > 0)
            if len(presses) != 2 or not presses[0] or a[:, 6:].any():
                continue
            run = int(presses[0])
            if np.ptp(a[:run, 1]) > 1.e-5:
                continue
            groups.setdefault(run, []).append((x, a))
        for run, rows in groups.items():
            samples = np.array([np.append(_design(x), a[0, 1]-1.) for x, a in rows])
            moments = self.moments[run].cpu().numpy() + samples.T @ samples
            weights = np.linalg.solve(moments[:-1, :-1] + .001*np.eye(FEATURES), moments[:-1, -1])
            if not np.isfinite(weights).all():
                raise ValueError("Invalid double-jump steering calibration")
            self.moments[run].copy_(torch.from_numpy(moments))
            self.weights[run].copy_(torch.from_numpy(weights))
            motion = np.zeros((HORIZON, 3), dtype=np.float32)
            for _, a in rows:
                motion[:len(a), 0] += a[:, 0]-1.
                motion[:len(a), 1] += a[:, 5]
                motion[:len(a), 2] += 1
            self.motion[run].add_(self.motion.new_tensor(motion))
            distances = [float(x[10]*5200.) for x, _ in rows]
            self.near[run] = min(float(self.near[run]), min(distances))
            self.far[run] = max(float(self.far[run]), max(distances))
            self.count[run] += len(rows)

    def plan(self, states):
        eligible = ((states[:, FAMILY] > 0) & (states[:, TASK] > 0) & (states[:, 35] > 0)
                    & (states[:, 26] > .99) & (states[:, 10] > 0) & (states[:, 23] > 0))
        if not eligible.any():
            return None
        runs = np.flatnonzero(self.count.cpu().numpy() >= 24)
        if not len(runs):
            return None
        near, far = self.near.cpu().numpy()[runs], self.far.cpu().numpy()[runs]
        weights, history = self.weights.cpu().numpy(), self.motion.cpu().numpy()
        motion = history[:, :, :2] / np.maximum(1., history[:, :, 2:])
        motion[:, :, 1] = motion[:, :, 1] >= .5
        ticks = np.zeros(len(states), dtype=int)
        steer = np.zeros(len(states))
        throttle = np.zeros((len(states), HORIZON))
        for i in np.flatnonzero(eligible):
            x = states[i].astype(np.float64)
            distance = x[10]*5200.
            # Interpolate between demonstrated run-ups, but leave starts
            # well beyond the observed range to the general policy.
            if distance < near.min()-45. or distance > far.max()+45.:
                continue
            k = np.maximum(near-distance, distance-far).argmin()
            run = runs[k]
            initial = float(np.clip(_design(x) @ weights[run], -1., 1.))
            pattern = motion[run]
            turn, error = _forecast(x, run, pattern, initial)
            if error > .02 and abs(turn) > .9 and run + 1 < HORIZON:
                # Full lock can still leave the ball outside the lane.
                # Compare one extra grounded decision, with the same
                # learned release and second press relative to takeoff.
                later = np.insert(pattern, run, pattern[run-1], axis=0)[:HORIZON]
                other, miss = _forecast(x, run+1, later, turn*run/(run+1))
                if miss < error:
                    run, turn, error, pattern = run+1, other, miss, later
            if np.isfinite(error):
                ticks[i], steer[i], throttle[i] = run, turn, pattern[:, 0]
        return Approach(ticks, steer, throttle) if ticks.any() else None


def plan_jump(actor, states):
    pilot = getattr(actor, "actor", actor)
    head = getattr(pilot, "jump_aim", None)
    return head.plan(states) if isinstance(head, JumpAim) else None
