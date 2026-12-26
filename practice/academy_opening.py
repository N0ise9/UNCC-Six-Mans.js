"""Recognize practiced kickoff approaches from current motion in attack coordinates."""
import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from neural_features import OBJECTIVES, V3_WIDTH


FAMILY, TASK = OBJECTIVES["kickoff"]
LANES = np.array([-2048., -256., 0., 256., 2048.])
HORIZON = 42  # At 15 Hz the initial touch must come within 2.8 seconds.


def _pose(x):
    # Position, velocity, forward and up vectors, wheels, dodge and jump.
    # The clock, opponent assignment and the seed are deliberately absent.
    return np.column_stack((x[:, 19:22]*104., x[:, 22:25]*10., x[:, 25:31],
                            x[:, 35], x[:, 6], x[:, V3_WIDTH+5]))


class Opening(nn.Module):
    """Fit a bounded set of state and control prototypes for each legal spawn."""

    def __init__(self):
        super().__init__()
        shape = (len(LANES), HORIZON)
        self.register_buffer("counts", torch.zeros(*shape, dtype=torch.long))
        self.register_buffer("poses", torch.zeros(*shape, 15))
        self.register_buffer("responses", torch.zeros(*shape, 8))

    def fit(self, demos, skill, stage):
        counts = np.zeros(self.counts.shape, np.int64)
        poses = np.zeros(self.poses.shape)
        responses = np.zeros(self.responses.shape)
        for row in demos:
            if (not row["success"] or not direct_instructor(row, allow_missing=True)
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"]
            if not (x[0, FAMILY] and x[0, TASK] and x[0, 3] and x[0, 35]):
                continue
            lane = np.abs(LANES - x[0, 19]*5200.).argmin()
            # Pool only the approach. A deflection or a rival's reply must
            # never become a control target for the next stationary ball.
            n = int(np.count_nonzero(x[:, 3]))
            if not 0 < n <= HORIZON or not x[:n, 3].all():
                continue
            counts[lane, :n] += 1
            poses[lane, :n] += _pose(x[:n])
            responses[lane, :n] += row["actions"][:n]
        if not counts.any():
            return
        batch = self.counts.new_tensor(counts)
        self.counts.add_(batch)
        share = (batch / self.counts.clamp_min(1)).unsqueeze(-1)
        for target, sums in ((self.poses, poses), (self.responses, responses)):
            target.lerp_(target.new_tensor(sums / np.maximum(1, counts[..., None])), share)

    def apply(self, states, choices):
        active = (states[:, FAMILY] > 0) & (states[:, TASK] > 0) & (states[:, 3] > 0)
        if not active.any():
            return
        trained = self.counts.cpu().numpy() >= 4
        if not trained.any():
            return
        # Use the actual pose rather than a stored sequence of timed inputs.
        # A bump, missed jump or unfamiliar approach leaves the network in control.
        centres = self.poses.cpu().numpy()[trained]
        distance = np.square(_pose(states[active])[:, None] - centres).sum(axis=2)
        known = distance.min(axis=1) < .16
        result = self.responses.cpu().numpy()[trained][distance.argmin(axis=1)]
        result[:, 5:] = result[:, 5:] >= .5
        choices[np.flatnonzero(active)[known]] = result[known]
