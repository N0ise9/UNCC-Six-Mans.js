"""Transfer a verified airborne touch sequence to a new approach and rebound."""
from math import atan2
from zlib import crc32

import numpy as np
import RocketSim as rs
import torch
from torch import nn

from academy_chain import _analog, _project, _turn, ceiling_route
from academy_feedback import direct_instructor, requirements
from academy_passing import _bank_pose
from arena import Controls
from neural_air import _TOUCHES
from neural_features import OBJECTIVES


CEILING = "ceiling_musty_double"
CHAINS = (*_TOUCHES, CEILING)
CAPACITY = 192


def _pose(x, key):
    family, task = OBJECTIVES[key]
    if not x[family] or not x[task] or x[8] or bool(x[35]) != (key == CEILING) or x[36]:
        return None
    f = _bank_pose(x)
    if key == CEILING and (f.me.pos[2] < 1900 or x[30] >= 0.):
        return None
    if f.me.vel[1] <= f.velocity[1] or f.me.pos[1] >= f.ball[1]:
        return None
    return f


def _coast(frame, tick):
    # Estimate when we reach a learned boost-on gap. The car coasts
    # freely and the ball slows down slightly at each physics step.
    k = .97 ** (1/120)
    t = tick/15
    flight = k * (1-k**(8*tick)) / (120*(1-k))
    gap = frame.ball[1]-frame.me.pos[1]+flight*frame.velocity[1]-t*frame.me.vel[1]
    return gap


def _features(f):
    return (f.me.vel[1]/120., (f.me.vel[1]-f.velocity[1])/80.,
            f.me.vel[2]/450., f.ball[2]/400., f.velocity[2]/450.)


def _ceiling_sample(f, y):
    jumps = np.flatnonzero(y[:, 5])
    if len(jumps) < 2:
        return None
    first, dodge = int(jumps[0]), int(jumps[-1])
    pursuit = np.flatnonzero(y[dodge:, 6]) + dodge
    if not len(pursuit) or pursuit[-1]-pursuit[0]+1 != len(pursuit):
        return None
    # Save time to reach the feed at take-off, independent of how long
    # this particular approach spent driving on the ceiling.
    closing = f.me.vel[1]-f.velocity[1]
    lead = (f.ball[1]-f.me.pos[1])/closing-first/15
    return (*_features(f), lead, len(jumps)-1, dodge-first, int(y[:dodge, 6].sum()),
            int(pursuit[0])-first, len(pursuit))


def _ceiling_profiles(f, bank):
    closing = f.me.vel[1]-f.velocity[1]
    eta = (f.ball[1]-f.me.pos[1])/closing
    seen = set()
    # The departure is learned from the gap and closing speed. Nearby
    # feeds can still reverse earlier or later at the backboard.
    for row in bank[np.argsort(np.sum((bank[:, :5]-_features(f))**2, axis=1))]:
        wait = max(0, round(15*(eta-row[5])))
        if wait > 15:
            continue
        line = wait, *map(int, row[6:])
        if line not in seen:
            seen.add(line)
            yield line
    for wait, hold, dodge, launch, start, burn in sorted(seen):
        for dt, extra in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (2, -1)):
            line = wait, hold, dodge, launch, start+dt, burn+extra
            if line not in seen and start+dt > dodge and burn+extra >= 2:
                seen.add(line)
                yield line
        if launch > hold:
            yield wait, hold, dodge, launch-1, start, burn


def _sample(x, y, key):
    f = _pose(x, key)
    if f is not None and key == CEILING:
        return _ceiling_sample(f, y)
    burn = np.flatnonzero(y[:, 6])
    pulse = np.flatnonzero(y[:, 2] != 1.)
    if (f is None or not len(burn) or burn[-1]-burn[0]+1 != len(burn)
            or len(pulse) > 2 or np.any(y[:, 5])):
        return None
    start = int(burn[0])
    # A neutral pitch has no timestamp. Keep the end of the burn as
    # the reference for optional trim on an otherwise flat approach.
    tick = int(pulse[0]) if len(pulse) else int(burn[-1])
    trim = int(pulse[1]) if len(pulse) == 2 else -1
    return (*_features(f), _coast(f, start), len(burn), tick-start, float(y[tick, 2])-1.,
            trim-start if trim >= 0 else -1, float(y[trim, 2])-1. if trim >= 0 else 0.)


class ChainAim(nn.Module):
    """Separate banks for each touch count. Store parameters, never exam trajectories."""
    def __init__(self):
        super().__init__()
        self.register_buffer("examples", torch.zeros(len(CHAINS), dtype=torch.long))
        self.register_buffer("recent", torch.full((len(CHAINS), CAPACITY), -1, dtype=torch.long))
        self.register_buffer("profiles", torch.zeros(len(CHAINS), CAPACITY, 11, dtype=torch.float64))

    @staticmethod
    def upgrade(weights, prefix):
        """Append an empty ceiling bank to checkpoints from the three aerial chains."""
        for name, default in (("examples", 0), ("profiles", 0.), ("recent", -1)):
            key = prefix + name
            old = weights.get(key)
            if old is not None and old.shape[0] == len(_TOUCHES):
                weights[key] = torch.cat((old, torch.full_like(old[:1], default)))

    def _load_from_state_dict(self, state_dict, prefix, *args):
        self.upgrade(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def fit(self, key, demos, skill, stage):
        i = CHAINS.index(key)
        count = int(self.examples[i])
        stamps = self.recent[i].cpu().numpy().copy()
        bank = self.profiles[i].cpu().numpy().copy()
        for row in demos:
            if (not direct_instructor(row) or not row["success"] or row["error"] > 2.
                    or not all(requirements(skill, stage, row["error"], row["seconds"],
                                            row["efficiency"], row["stability"]).values())):
                continue
            x = row["states"][0]
            stamp = crc32(x[9:36].tobytes())
            if stamp in stamps:
                continue
            profile = _sample(x, row["actions"], key)
            if profile is None or not np.isfinite(profile).all():
                continue
            slot = count % CAPACITY
            bank[slot], stamps[slot] = profile, stamp
            count += 1
        self.profiles[i].copy_(torch.from_numpy(bank))
        self.recent[i].copy_(torch.from_numpy(stamps))
        self.examples[i] = count


def _forecast(f, required, turn, start, burn, pulse, pitch, trim, correction):
    path = [Controls(boost=start <= t < start+burn,
                     yaw=turn[t] if t < len(turn) else 0.,
                     pitch=pitch if t == start+pulse else correction if trim >= 0 and t == start+trim else 0.)
            for t in range(start+burn+26)]
    error, used = _project(f, path, required)
    return error, path[:used] if used else None


def _proposals(frame, bank):
    order = np.argsort(np.sum((bank[:, :5]-_features(frame))**2, axis=1))
    gaps = np.array([_coast(frame, t) for t in range(32)])
    seen = {}
    for i in order:
        gap, burn, pulse, pitch, trim, correction = bank[i, 5:]
        start = int(np.abs(gaps-gap).argmin())
        option = start, int(burn), int(pulse), pitch, int(trim), correction
        if option not in seen:
            seen[option] = None
            yield option
        if len(seen) >= 12:
            break
    # Small variations in launch and contact angle change the rebound
    # height. Only expand the search if the closest observed lines miss.
    for start, burn, pulse, pitch, trim, correction in list(seen)[:4]:
        for delta in (.01, -.01, .025, -.025, .05, -.05, .08, -.08, .10, -.10, .18, -.18):
            yield start, burn, pulse, _analog(pitch+delta), trim, correction
    # With no pitch pulse in the examples the timing is unobserved.
    # Try trimming earlier in the pursuit and vary how long we stay
    # on boost. Verify that each extra touch remains distinct.
    neutral = next((line for line in seen if line[3] == 0. and line[4] < 0), None)
    if neutral:
        start, burn = neutral[:2]
        for shift in (0, 1, -1, 2):
            pulse = round(burn*2/3)+shift
            for extra in (0, 1, -1, -2):
                if pulse >= burn+extra:
                    continue
                for pitch in (0., -.1, .1, -.2, .2, -.4, .4, -.8, -1.):
                    yield start, burn+extra, pulse, _analog(pitch), -1, 0.


def _route(frame, required, bank):
    m = frame.me
    rot = rs.Angle(yaw=m.yaw, pitch=m.pitch, roll=m.roll).as_rot_mat()
    turn = [_analog(v) for v in _turn(atan2(rot.forward.x, -rot.right.x))]
    best, choice = float("inf"), None
    for line in _proposals(frame, bank):
        err, path = _forecast(frame, required, turn, *line)
        if err < best:
            best, choice = err, path
            if err < .8:
                break
    return choice


def plan_chains(actor, states):
    model = getattr(getattr(actor, "actor", actor), "chain_aim", None)
    if not isinstance(model, ChainAim):
        return None
    plans = {}
    for i, key in enumerate(CHAINS):
        count = int(model.examples[i])
        if count < 24:
            continue
        bank = model.profiles[i, :count].cpu().numpy()
        for j, x in enumerate(states):
            frame = _pose(x, key)
            if frame:
                path = (ceiling_route(frame, _ceiling_profiles(frame, bank))
                        if key == CEILING else _route(frame, _TOUCHES[key], bank))
                if path:
                    plans[j] = key, path
    if not plans:
        return None

    def apply(rows, actions, indices, tick):
        for x, action, i in zip(rows, actions, indices, strict=True):
            if i not in plans:
                continue
            key, path = plans[i]
            family, task = OBJECTIVES[key]
            # A ceiling launch starts with the wheels planted upside down.
            # A subsequent wall or floor landing still cancels the route.
            ceiling = key == CEILING and x[21]*5200. >= 1900 and x[30] < 0.
            if tick >= len(path) or (x[35] and not ceiling) or x[36] or not (x[family] and x[task]):
                del plans[i]
                continue
            cmd = path[tick]
            action[:] = (1.+cmd.throttle, 1., 1.+cmd.pitch, 1.+cmd.yaw, 1., cmd.jump, cmd.boost, 0.)
    return apply
