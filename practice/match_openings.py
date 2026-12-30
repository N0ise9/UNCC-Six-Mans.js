"""Judge kickoff consequences after the 50, without prescribing the inputs."""
from collections import deque
from dataclasses import replace
from math import hypot, inf
from random import Random

from arena import Controls

from match_outcomes import controlled, on_target
from match_rollout import CONTROL_HZ, MOTOR_HZ
from neural_intercept import HORIZON, intercepts
from neural_kickoff import spawn_role

SETTLE = round(1.2*MOTOR_HZ)
CONTEST = round(.15*CONTROL_HZ)
WAIT = 4*MOTOR_HZ
METRICS = ("games", "wins", "neutral", "losses", "first", "unanswered", "stalled")


def advantage(frames, side):
    """Symmetric estimate in [-1, 1]. Scores here are the current play's delta."""
    f = frames[side]
    if any(f.scores):
        return f.scores[side] - f.scores[1-side]
    shot = int(on_target(f, side)) - int(on_target(f, 1-side))
    if shot:
        return .85*shot
    possession = int(any(map(controlled, frames[side::2]))) - int(any(map(controlled, frames[1-side::2])))
    # A back pass to a teammate can be a win. Driving the ball to their
    # corner for an uncontested opponent pickup needn't be one.
    depth = max(-1., min(1., f.me.direction*f.ball[1]/2200.))
    if possession:
        return .65*possession + .25*depth
    times = [HORIZON, HORIZON]
    for hit in intercepts(f).values():
        times[hit.car.team] = min(times[hit.car.team], hit.time)
    race = max(-1., min(1., (times[1-side]-times[side])/.65))
    return .45*depth + .40*race


class Challenger:
    """Vary a training rival's approach with real inputs from a normal spawn.

    Mirror-perfect run-ups miss the second collision seen on LAN. Delaying
    the other car's launch by a few physics ticks can turn a clean first
    touch into a lost 50. Never delay the learner or alter a held-out start.
    """
    def __init__(self, frames, side, seed):
        rng = Random(seed ^ (1 << 125))
        self.slot = min(range(side, len(frames), 2), key=lambda i: spawn_role(frames[i]))
        x = frames[self.slot].me.pos[0] * frames[self.slot].me.direction
        self.delay = deque([Controls()]*rng.randrange(8))
        self.offset = (1 if x > 0 else -1)*rng.uniform(-.04, .22) if abs(x) > 1000 else 0.
        self.tick = 0

    def apply(self, frames, commands):
        if not frames[self.slot].kickoff:
            return
        action = commands[self.slot]
        # Perturb the diagonal's initial steering interval before buffering.
        if self.offset and 16 <= self.tick < 24:
            action = replace(action, steer=max(-1., min(1., action.steer+self.offset)))
        self.tick += 1
        self.delay.append(action)
        commands[self.slot] = self.delay.popleft()


class Opening:
    """Measure one restart. Credit the original decision after observing the exit."""

    def __init__(self, frames, side, tick):
        self.side, self.start = side, tick
        self.taker = min(range(len(frames)//2), key=lambda i: spawn_role(frames[2*i+side]))
        self.impact = None
        self.gap = 0.

    def taker_contested(self, hits):
        """A support player's touch cannot qualify the taker's new run."""
        when = hits.get(2*self.taker+self.side)
        return when is not None and when <= min(hits.values())+CONTEST

    def step(self, tick, after, hits, counts, credit):
        """Return True once settled. A truncated window is never a free draw."""
        side = self.side
        if self.impact is None:
            if not hits:
                if tick-self.start+1 < WAIT:
                    return False
                # Both teams stalled. No repeat payment for a stationary ball.
                counts.update(games=1, neutral=1, stalled=1)
                credit(self.taker, tick, -.25)
                return True
            self.impact = tick
            self.gap = hypot(*after[2*self.taker+side].me.pos[:2])
        if tick-self.impact < SETTLE and not any(after[side].scores):
            return False

        # First-touch order comes from the physics clock, including collisions
        # inside the same decision. Neither racing nor contact earns a bonus.
        ours = min((t for i, t in hits.items() if i % 2 == side), default=inf)
        theirs = min((t for i, t in hits.items() if i % 2 != side), default=inf)
        missed = theirs+CONTEST < ours
        value = advantage(after, side)
        counts.update(games=1, first=int(ours < theirs), unanswered=int(missed))
        counts["wins" if value >= .25 else "losses" if value <= -.25 else "neutral"] += 1

        # Let the team learn support play too. Only the original taker gets
        # the graded cost of leaving a losing challenge uncontested. A fake
        # that delivers possession or scores never incurs that cost.
        for i in range(len(after)//2):
            weight = .45 if i == self.taker else .12
            reward = weight*value
            if i == self.taker and missed and value <= 0.:
                # Keep fine differences near the ball and some slope all
                # the way back to the deepest spawn. Cap the cost at .25.
                reward -= .05 + .15*min(1., self.gap/2000.) + .05*min(1., self.gap/5000.)
            credit(i, self.impact, reward)
        return True
