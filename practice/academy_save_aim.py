"""Transfer verified wall and roof launches to the incoming shot."""
from zlib import crc32

import numpy as np
import torch
from torch import nn

from academy_feedback import direct_instructor, requirements
from academy_passing import _bank_pose
from academy_wall_defense import _forecast, _path
from neural_features import OBJECTIVES


SKILLS = ("backboard_clear", "squishy_save")
CAPACITY = 256
MIN_EXAMPLES = 24


def _geometry(frame):
    # Keep inside and outside approaches distinct, mirror the wings.
    dx = frame.ball[0] - frame.me.pos[0]
    toward = 1 if dx > 0 else -1
    vx, vy, vz = frame.velocity
    return toward, (3.*(toward*frame.ball[0] < 0), abs(dx)/65., toward*vx/200.,
                    vy/500., (frame.ball[1]-frame.me.pos[1])/500.,
                    (frame.ball[2]-frame.me.pos[2])/200., vz/200.)


def _active(x, key):
    family, task = OBJECTIVES[key]
    return x[family] and x[task] and x[35] and not x[8] and not x[36]


def _sample(key, row):
    x, actions = row["states"][0], row["actions"]
    if not _active(x, key) or not np.isfinite(actions).all():
        return None
    toward, geometry = _geometry(_bank_pose(x))
    sign = -toward if key == "backboard_clear" else toward
    jumps = np.flatnonzero(actions[:, 5])
    turn = sign*(actions[0, 1]-1.)
    if len(jumps) < 2 or not jumps[0] or turn <= .2:
        return None
    launch = int(jumps[0])
    dodge = int(jumps[1]-launch) if jumps[1] > launch+1 else 0
    switch = np.count_nonzero(actions[:, 1] != 1.)
    burn = np.count_nonzero(actions[:, 6])
    yaw = sign*(actions[launch, 3]-1.)
    pitch = actions[launch, 2]-1.
    return (*geometry, launch, burn, switch, dodge, yaw, pitch, turn)


def _slot(bank, count, sample):
    """Keep one verified copy of each distinct launch and aerial correction."""
    slot = count % len(bank)
    if count < len(bank):
        return slot
    # Steering is fitted again at inference. Losing the last of a particular
    # jump, boost, yaw or pitch pattern cannot be repaired by steering alone.
    profiles = bank[:, 7:13]
    if (np.array_equal(profiles[slot], np.asarray(sample[7:13], dtype=bank.dtype))
            or np.count_nonzero(np.all(profiles == profiles[slot], axis=1)) > 1):
        return slot
    _, groups, sizes = np.unique(profiles, axis=0, return_inverse=True, return_counts=True)
    donors = np.flatnonzero(groups.reshape(-1) == sizes.argmax())
    return int(donors[count % len(donors)]) if len(donors) > 1 else slot


class SaveAim(nn.Module):
    """Bounded banks of observed approaches, never replay frames or scenario IDs."""
    def __init__(self):
        super().__init__()
        n = len(SKILLS)
        self.register_buffer("examples", torch.zeros(n, dtype=torch.long))
        self.register_buffer("recent", torch.full((n, CAPACITY), -1, dtype=torch.long))
        self.register_buffer("bank", torch.zeros(n, CAPACITY, 14))

    def fit(self, key, demos, skill, stage):
        i = SKILLS.index(key)
        count = int(self.examples[i])
        recent, bank = (buf[i].cpu().numpy().copy() for buf in (self.recent, self.bank))
        for row in demos:
            if (not row["success"] or not direct_instructor(row) or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            stamp = crc32(row["states"][0, 9:36].tobytes())
            if stamp in recent:
                continue
            sample = _sample(key, row)
            if sample is None:
                continue
            slot = _slot(bank, count, sample)
            recent[slot], bank[slot] = stamp, sample
            count += 1
        self.examples[i] = count
        self.recent[i].copy_(torch.from_numpy(recent))
        self.bank[i].copy_(torch.from_numpy(bank))


def _aim(key, frame, bank):
    """Use the closest successful timing of each type and retarget the turn."""
    toward, geometry = _geometry(frame)
    board = key == "backboard_clear"
    sign = -toward if board else toward
    nearest = np.argsort(np.sum((bank[:, :7]-geometry)**2, axis=1))
    best, path, tried = float("inf"), None, {}
    for i in nearest:
        profile = tuple(bank[i, 7:13].tolist())
        if profile in tried:
            continue
        tried[profile] = None
        turn = float(bank[i, -1])
        lo, hi = .201, 1.
        for _ in range(12):
            candidate = _path(profile, sign, turn)
            error, valid = _forecast(frame, board, candidate, toward)
            if valid and abs(error) < best:
                best, path = abs(error), candidate
                if best < .65:
                    return path
            if error > 0.:
                lo = turn
            else:
                hi = turn
            turn = (lo+hi)*.5
        if best < 1.35:
            return path
    # A glancing impact can switch the contact frame and reverse the
    # turn-to-exit relationship. Only if the first search failed, sample
    # both sides of the bend and trim the best turn at a finer interval.
    best_profile = None
    for profile in tried:
        for i in range(40):
            turn = .22 + i*.02
            candidate = _path(profile, sign, turn)
            error, valid = _forecast(frame, board, candidate, toward)
            if valid and abs(error) < best:
                best, path, best_profile = abs(error), candidate, profile
                if best < 1.35:
                    return path
    if best_profile is not None:
        start = abs(path[0].steer)
        for i in range(-9, 10):
            turn = start + i*.002
            if not i or turn > 1.:
                continue
            candidate = _path(best_profile, sign, turn)
            error, valid = _forecast(frame, board, candidate, toward)
            if valid and abs(error) < best:
                best, path = abs(error), candidate
                if best < 1.35:
                    return path
    return path


def plan_saves(actor, states):
    model = getattr(getattr(actor, "actor", actor), "wall_save_aim", None)
    if not isinstance(model, SaveAim):
        return None
    paths = {}
    for i, key in enumerate(SKILLS):
        count = int(model.examples[i])
        if count < MIN_EXAMPLES:
            continue
        bank = model.bank[i, :count].cpu().numpy()
        for j, x in enumerate(states):
            if _active(x, key):
                path = _aim(key, _bank_pose(x), bank)
                if path:
                    paths[j] = key, path
    if not paths:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, j in zip(rows, actions, indices, strict=True):
            if j not in paths:
                continue
            key, path = paths[j]
            family, task = OBJECTIVES[key]
            if tick >= len(path) or x[8] or x[36] or not (x[family] and x[task]):
                del paths[j]
                continue
            cmd = path[tick]
            action[:] = (2., 1.+cmd.steer, 1.+cmd.pitch, 1.+cmd.yaw, 1., cmd.jump, cmd.boost, 0.)
    return apply
