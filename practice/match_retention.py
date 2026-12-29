"""Keep verified, short sequences as demonstrations, independent of PPO returns."""
from collections import Counter
from functools import lru_cache
from math import hypot, log1p
from random import Random

import numpy as np

from arena import Controls
from match_policy import BASE_WIDTH, N


LIMIT = 128
LENGTH = 8       # one proposal lasts just over half a second at 15 Hz
LEAD = 3         # include the approach, not just the last car-ball contact
FOLLOW = 42      # same delayed attribution horizon as match_outcomes
EVENTS = {"save": 1.4, "shot": 1.35, "pass": 1.15, "control": .9, "pressure": .7}
# These additional outcomes require telemetry from both sides of a live
# practice play. An event name in an imported game is insufficient evidence.
QUALITY = {**EVENTS, "aerial": 1.25, "challenge": 1.1, "recovery": .95}
FAILURES = ("giveaway", "ownGoal", "conceded")
SOURCES = ("assisted", "autonomous", "teacher")
CHECKS = 4


def _approach(state):
    """Compare what the next half-second looks like from the driver's seat.

    Decode match_policy.read's team-oriented coordinates before rotating them.
    The arena's axes have different scales. Distance errors matter more during
    a catch than during the run-up to a challenge across midfield.
    """
    (px, py, pz, vx, vy, vz, c, s, pitch, roll, boost, ground, flip, _, touched,
     bx, by, bz, dx, dy, dz, eta, ix, iy, iz, race, rank, danger) = state[:28].tolist()
    if not c and not s:
        c = 1.
    bx, by, bz = bx*8200., by*10400., bz*2050.
    vx, vy = vx*2300., vy*2300.
    dx, dy = dx*6000., dy*6000.
    gap = hypot(bx, by)
    scale = 1./(130.+gap)
    along, across = (c*bx+s*by)*scale, (c*by-s*bx)*scale
    forward, lateral = c*vx+s*vy, c*vy-s*vx
    # Two otherwise alike approaches can require opposite turns after a
    # rebound. Check the forecast contact as well as the present ball.
    ix, iy = (ix-px)*4100., (iy-py)*5200.
    intercept = 1./(180.+hypot(ix, iy))
    # Where is the closest challenger relative to us in a quarter-second?
    # Keep immediate proximity too, even when a fast rival will pass us.
    threat, ahead, side = 0., 0., 0.
    for at in (58, 71, 84):
        if at+13 > len(state) or not state[at] or state[at+11]:
            continue
        x, y, h, u, v = state[at+1:at+6].tolist()
        x, y = x*8200., y*10400.
        z = 2050.*(h-pz)
        now = hypot(x, y, z)
        xx, yy = x+.25*(2300.*u-vx), y+.25*(2300.*v-vy)
        dist = hypot(xx, yy, z)
        if dist < now:
            x, y = xx, yy
        else:
            dist = now
        risk = max(0., 1.-dist/1550.)
        if risk > threat:
            threat = risk
            ahead, side = risk*(c*x+s*y)/(dist+100.), risk*(c*y-s*x)/(dist+100.)

    # Categorical mismatches cannot be cancelled out by closeness elsewhere.
    # Heading and field position contribute softly except close to a boundary.
    return (2.*ground, 2.*flip, 2.*danger, 4.*rank, 2.*touched,
            pz*6., pitch*2.4, roll*2., vz*2., forward/900., lateral/700.,
            .75*c, .75*s, .45*boost, .6*(boost < .05),
            log1p(gap/220.), along*1.5, across*2., .38*py, .3*px,
            bz/420., (c*dx+s*dy)/1850., (c*dy-s*dx)/1550., dz*4.,
            (c*ix+s*iy)*intercept, (c*iy-s*ix)*intercept*1.6, iz*3.,
            eta*1.5, race*1.2, threat*1.5, ahead*1.4, side*1.6,
            2.*((px > .91)-(px < -.91)), 2.*((py > .91)-(py < -.91)))


@lru_cache(maxsize=2)
def _geometry(width, packed):
    # The two sides of self-play can receive distinct snapshots. Pickling a
    # snapshot for a worker may make its arrays writable. Key by content.
    starts = np.frombuffer(packed, np.float32).reshape(-1, width)
    return np.array([_approach(x) for x in starts], np.float32)


def nearby(starts, state):
    """Return a compatible demonstration or defer to a fresh Academy plan."""
    if not len(starts):
        return None
    rows = _geometry(starts.shape[1], np.asarray(starts, np.float32).tobytes())
    delta = rows-np.asarray(_approach(state), np.float32)
    cost = np.einsum("ij,ij->i", delta, delta)
    best = int(cost.argmin())
    # Every difference above is a fraction of the permitted total error.
    # No single large mismatch can be hidden by otherwise similar movement.
    return best if cost[best] < 1. else None


def _situation(row):
    """Preserve uncommon approaches even among lessons of the same kind."""
    x = row[2][0]
    return (*row[:2], bool(x[11]), bool(x[26]), bool(x[27]),
            x[17] > .18, hypot(*x[3:5]) > .55, x[25] < 0.)


def _valid(x, commands):
    return (np.isfinite(x).all() and not x[..., 13].any()
            and not x[..., BASE_WIDTH-N:BASE_WIDTH].any() and not x[..., -8:].any()
            and np.isfinite(commands).all() and (np.abs(commands[..., :5]) <= 1.).all()
            and np.isin(commands[..., 5:], (0., 1.)).all())


def _sequence(rows, width):
    # Keep the actual absolute commands issued at the decision boundary.
    # PPO records contain noisy latent samples or residuals, not these controls.
    x = np.empty((LENGTH, width), np.float32)
    actions = np.empty((LENGTH, 8), np.float32)
    for i, (obs, cmd) in enumerate(rows):
        if not isinstance(obs, np.ndarray) or obs.shape != (width,) or not isinstance(cmd, Controls):
            return None
        x[i] = obs
        actions[i] = (cmd.throttle, cmd.steer, cmd.pitch, cmd.yaw, cmd.roll,
                      cmd.jump, cmd.boost, cmd.handbrake)
    # Same observation contract as match_free_play.bootstrap. Preserve previous
    # executed inputs and flip availability. Never modify the on-policy arrays.
    x[:, BASE_WIDTH-N:BASE_WIDTH] = 0.
    x[:, -8:] = 0.
    if not _valid(x, actions) or np.max(np.abs(x)) > 65504. or not actions.any():
        return None
    # Compress observations only. Keep fine steering, braking and rotation.
    return x.astype(np.float16), actions


def _windows(game, width):
    """Events use absolute ticks and learner-local seat indices."""
    examples = game.get("examples")
    paths = examples or game.get("paths")
    if not paths or (not examples and not game.get("commands")):
        return
    source = game.get("source")
    if source == "contested":
        if game.get("training") is not True or game.get("passed") is not True:
            return
    elif source not in ("regulation", "retry", "replay", "lan"):
        return
    sparring = source == "regulation" and game.get("sparring") is True
    if examples and source != "retry" and not sparring:
        return
    events = game.get("events", ())
    offset = game.get("firstTick", 0)
    bad = [(tick-offset, seat, kind) for tick, seat, kind in events if kind in FAILURES]
    # A short retake must actually solve the problem. A late goal against
    # cannot turn into a lesson just because an early challenge was won.
    if source != "regulation" and (bad or any(game.get("counts", {}).get(k)
                                             for k in ("giveaways", "ownGoalTouches", "goalsAgainst"))):
        return
    # One shot can also win a challenge. Keep the strongest verified label.
    used = set()
    for tick, seat, kind in sorted(events, key=lambda e: -QUALITY.get(e[2], 0.)):
        if kind not in EVENTS or not isinstance(seat, int) or not 0 <= seat < len(paths):
            continue
        end = tick-offset
        path = paths[seat]
        if not LENGTH-1 <= end < len(path):
            continue
        if not examples and (seat >= len(game["commands"]) or len(game["commands"][seat]) != len(path)):
            continue
        # Stop inspecting consequences at a reset. The next goal or kickoff
        # belongs to a different play even when both are in the same batch.
        until = min(len(path)-1, end+FOLLOW)
        if sparring:
            until = next((i-1 for i in range(end+1, until+1) if path[i][0][13]), until)
        elif not examples:
            until = next((i for i in range(end, until+1) if path[i][2]), until)
        for lead in range(LEAD):
            stop = end+1-lead*LENGTH
            start = stop-LENGTH
            if start < 0 or any(start <= t <= until and (j == seat or reason != "giveaway")
                                for t, j, reason in bad):
                break
            if not examples and any(done for _, _, done in path[start:end]):
                break
            if (seat, start) in used:
                continue
            if examples:
                rows = [(obs, cmd) for obs, cmd, _ in path[start:stop]]
            else:
                rows = [(path[i][0][0], game["commands"][seat][i]) for i in range(start, stop)]
            pair = _sequence(rows, width)
            if pair is None:
                break
            used.add((seat, start))
            yield kind, *pair


class Retention:
    """A checkpointed, bounded bank with no optimizer history or raw game IDs."""
    def __init__(self, state=None):
        from match_freedom import INPUTS
        self.width = INPUTS
        self.entries = []
        self.accepted = self.streak = self.assessed = 0
        if state is not None:
            self._restore(state)

    def collect(self, games, *, direct):
        before = self.accepted
        for game in games:
            source = "teacher" if game.get("examples") else "autonomous" if direct else "assisted"
            for kind, x, commands in _windows(game, self.width):
                self.admit(source, kind, x, commands)
        return self.accepted-before

    def admit(self, source, kind, x, commands):
        """One verified, finite sequence after its play's outcome is known."""
        if (source not in SOURCES or kind not in QUALITY or
                x.shape != (LENGTH, self.width) or x.dtype != np.float16 or
                commands.shape != (LENGTH, 8) or commands.dtype != np.float32 or
                not _valid(x, commands) or not commands.any()):
            raise ValueError("Invalid retained sequence")
        # Identical retries should not fill the library. A new outcome
        # can replace the previous one only when it is stronger.
        duplicate = next((i for i, row in enumerate(self.entries)
                          if np.array_equal(x[0], row[2][0])), None)
        if duplicate is not None:
            if QUALITY[self.entries[duplicate][1]] >= QUALITY[kind]:
                return
            self.entries.pop(duplicate)
        elif len(self.entries) == LIMIT:
            # Keep the source and skill mix balanced, then evict the
            # oldest overrepresented situation. Count the incoming
            # approach too so repeated retries replace similar runs.
            counts = Counter(row[:2] for row in self.entries)
            groups = [_situation(row) for row in self.entries]
            demand = Counter(groups)
            demand[_situation((source, kind, x, commands))] += 1
            i = max(range(LIMIT), key=lambda j: (counts[self.entries[j][:2]], demand[groups[j]]))
            self.entries.pop(i)
        self.entries.append((source, kind, x, commands))
        self.accepted += 1

    def assess(self, generation, direct, reference):
        """Fade on repeated independent comparisons. Regression reopens coaching."""
        required = ("wins", "losses", "goalsFor", "goalsAgainst", "touches")
        if (generation <= self.assessed or direct.get("games", 0) < 6
                or direct["games"] != reference.get("games")
                or any(k not in direct or k not in reference for k in required)):
            return
        self.assessed = generation
        # Neither touch farming nor a batch of scoreless, inactive draws is
        # evidence of independent control. Only aggregate scores enter here.
        def results(row):
            return row["wins"]-row["losses"], row["goalsFor"]-row["goalsAgainst"]

        good = (results(direct) >= results(reference)
                and direct["goalsAgainst"] <= reference["goalsAgainst"]
                and direct["touches"] >= max(1, .85*reference["touches"])
                and any(direct.get(key, 0) for key in ("goalsFor", "shots", "saves")))
        self.streak = min(CHECKS, self.streak+1) if good else 0

    @property
    def strength(self):
        return 1.-self.streak/CHECKS

    def lessons(self, step, limit=128):
        """Shuffle sequences, retaining adjacent button press and release labels."""
        if not self.strength or limit <= 0:
            return []
        order = list(self.entries)
        Random(step).shuffle(order)
        rows = []
        for _, kind, states, actions in order:
            for x, action in zip(states, actions):
                cmd = Controls(*map(float, action[:5]), *map(bool, action[5:]))
                rows.append((x.astype(np.float32), cmd, QUALITY[kind]))
                if len(rows) == limit:
                    return rows
        return rows

    def export(self):
        """Only causal starting observations and timed inputs for inference."""
        starts = np.empty((len(self.entries), self.width), np.float32)
        actions = np.empty((len(self.entries), LENGTH, 8), np.float32)
        for i, (_, _, x, y) in enumerate(self.entries):
            starts[i], actions[i] = x[0], y
        return starts, actions

    def report(self):
        n = len(self.entries)
        return dict(sequences=n, capacity=LIMIT, labels=n*LENGTH, accepted=self.accepted,
                    byKind=dict(Counter(row[1] for row in self.entries)),
                    bySource=dict(Counter(row[0] for row in self.entries)),
                    strength=self.strength, streak=self.streak, assessedAt=self.assessed)

    def state(self):
        import torch
        n = len(self.entries)
        x = np.empty((n, LENGTH, self.width), np.float16)
        y = np.empty((n, LENGTH, 8), np.float32)
        for i, (_, _, states, actions) in enumerate(self.entries):
            x[i], y[i] = states, actions
        return dict(version=1, accepted=self.accepted, streak=self.streak, assessed=self.assessed,
                    tags=[row[:2] for row in self.entries],
                    states=torch.from_numpy(x), actions=torch.from_numpy(y))

    def _restore(self, state):
        import torch
        tags = state.get("tags")
        x, y = state.get("states"), state.get("actions")
        if (state.get("version") != 1 or not isinstance(tags, list) or len(tags) > LIMIT
                or any(type(state.get(k)) is not int or state[k] < 0 for k in ("accepted", "streak", "assessed"))
                or state["accepted"] < len(tags) or state["streak"] > CHECKS
                or any(not isinstance(t, tuple) or len(t) != 2 or t[0] not in SOURCES or t[1] not in QUALITY
                       for t in tags)
                or not torch.is_tensor(x) or x.dtype != torch.float16 or x.shape != (len(tags), LENGTH, self.width)
                or not torch.is_tensor(y) or y.dtype != torch.float32 or y.shape != (len(tags), LENGTH, 8)):
            raise ValueError("Invalid retention checkpoint")
        x, y = x.detach().cpu().numpy(), y.detach().cpu().numpy()
        if not _valid(x, y) or not y.any(axis=(1, 2)).all():
            raise ValueError("Invalid retained demonstration")
        self.entries = [(*tag, obs.copy(), cmd.copy()) for tag, obs, cmd in zip(tags, x, y, strict=True)]
        self.accepted, self.streak, self.assessed = state["accepted"], state["streak"], state["assessed"]
