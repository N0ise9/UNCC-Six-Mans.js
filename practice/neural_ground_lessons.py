"""Find small steering changes that turn wide first touches into real shots."""
from collections import OrderedDict
from dataclasses import dataclass
from math import atan2, dist
from random import Random

import numpy as np
import torch

import neural_buildup
from neural_features import INPUTS
from neural_model import NeuralTeam
from neural_play import ScriptedTeam
from neural_trials import CoreAttempt, _car, _on_target, _play, reset_skill
from simulation import Simulation


@dataclass(frozen=True)
class _Start:
    size: int
    seed: int
    slot: int
    attack: bool
    level: float
    style: str
    seconds: int

    def reset(self, sim):
        sim.fresh_cars()
        rng = Random(self.seed)
        if self.attack:
            slot = neural_buildup.reset(sim, self.size, self.slot % 2, rng, self.level)
            if rng.random() < .75:
                # Keep the live defenders and passing lanes. Also train on
                # counterattacks with more speed and space on the run-up.
                frame = sim.frame(slot)
                u = rng.uniform
                x, y, _ = frame.ball
                gap = frame.me.direction * u(800, 1600)
                cx = frame.me.pos[0]
                yaw = atan2(gap, x + frame.velocity[0] * u(.1, 1.) - cx) + u(-.38, .38)
                car = _car(cx, y - gap, 17, yaw, u(500, 1350), frame.me.boost)
                sim._cars[slot].set_state(car)
                sim._observe()
            return slot
        reset_skill(sim, self.size, self.slot, "ground", rng, self.level, approaches=True)
        return self.slot


class _Driver:
    """Run normal uncued inference, changing one steering command on a retry."""
    def __init__(self, actor, seat, change):
        self.actor, self.seat, self.change = actor, seat, change
        self.rows = []

    def action_logits(self, x):
        policy = self.actor.action_logits(x)
        tick = len(self.rows)
        steer = int(policy[self.seat, 1].argmax())
        self.rows.append((x[self.seat].numpy(), steer))
        if self.change is not None and tick == self.change[0]:
            # NeuralTeam records this actual input for subsequent decisions.
            policy = policy.clone()
            policy[self.seat, 1, :] = 0
            policy[self.seat, 1, self.change[1]] = 1
        return policy


def _shoot(sim, start, actor, check, change=None):
    slot = start.reset(sim)
    driver = _Driver(actor, slot // 2, change)
    team = NeuralTeam(driver)
    opponent = ScriptedTeam(start.style)
    sides = (opponent, team) if slot % 2 else (team, opponent)
    trial = CoreAttempt("ground", sim.frame(slot))
    contact = None
    for _, goal, hits in _play(sim, start.size, sides, None, 180, regulation=start.seconds * 60,
                               trial=trial, slot=slot):
        tick = len(driver.rows) - 1
        if tick % 8 == 0:
            check()
        if not trial.closed:
            continue
        frame = sim.neural_frame(slot)
        if contact is not None:
            # Require the actual first strike to clear nearby traffic. A
            # teammate's redirect or an immediate block cannot verify aim.
            if any(hits) or frame.scores[1-slot % 2]:
                break
            if goal or tick >= contact + 5:
                return "shot", driver.rows
            continue
        if not hits[slot] or sum(hits) != 1 or frame.me.demolished:
            break
        if trial.success:
            if change is None or goal:
                return "shot", driver.rows
            contact = tick
            continue
        if change is not None:
            break
        x, y, z = frame.ball
        vx, vy, _ = frame.velocity
        d = frame.me.direction
        if (d*vy < 900 or z > 205 or frame.me.pos[2] > 80 or tick < 5
                or abs(x + vx*(5120*d - y)/vy) < 850 or _on_target(frame)):
            break
        # Keep viable passes out of the shooting lesson.
        if any(car.team == frame.me.team and not car.demolished and
               any(dist((car.pos[0] + t*car.vel[0], car.pos[1] + t*car.vel[1]),
                        (x + t*vx, y + t*vy)) < 950 for t in (.25, .5, .75, 1.))
               for car in frame.others):
            break
        return "wide", driver.rows
    return "other", driver.rows


def _correct(sim, start, actor, rows, rng, check):
    # Vary the timing as well as the correction. Even with a clear lane,
    # turning toward the net too early can strike the wrong edge of the ball.
    options = []
    for lead in (1, 2, rng.randint(3, 5), rng.randint(6, 8)):
        tick = len(rows) - 1 - lead
        if tick < 0:
            continue
        x, old = rows[tick]
        if x[35] == 1:
            alternatives = [steer for steer in range(3) if old != steer]
            rng.shuffle(alternatives)
            options.extend((tick, steer) for steer in alternatives)
    for tick, steer in options:
        check()
        result, replay = _shoot(sim, start, actor, check, (tick, steer))
        if result == "shot" and tick < len(replay) and np.array_equal(rows[tick][0], replay[tick][0]):
            return rows[tick][0].copy(), steer


class GroundLessons:
    def __init__(self):
        self.arenas = {}
        self.rows = OrderedDict()
        self.actor = None

    @torch.inference_mode()
    def practice(self, actor, rng, counts, check):
        self.actor = actor
        check()
        size = rng.randrange(1, 4)
        # A uniformly random clock almost never presents a final possession.
        clock = rng.choice((rng.randrange(3, 10), rng.randrange(10, 46), rng.randrange(46, 301)))
        start = _Start(size, rng.getrandbits(63), rng.randrange(2*size), rng.random() < .4,
                       rng.uniform(.3, 1.), rng.choice(("control", "aggressive", "defensive")), clock)
        if size not in self.arenas:
            self.arenas[size] = Simulation(start.seed, size, reference=True)
        sim = self.arenas[size]
        result, path = _shoot(sim, start, actor, check)
        counts["ground_tries"] += 1
        if result != "wide" or start.seed in self.rows:
            return
        counts["ground_wide"] += 1
        correction = _correct(sim, start, actor, path, rng, check)
        if correction is not None:
            self.rows[start.seed] = correction
            if len(self.rows) > 512:
                self.rows.popitem(last=False)
            counts["ground_fixed"] += 1
            counts["ground_rows"] += 1

    @torch.inference_mode()
    def sample(self, n, rng):
        if n <= 0 or len(self.rows) < 16:
            return None
        rows = rng.sample(list(self.rows.values()), min(n, len(self.rows)))
        x, targets = zip(*rows)
        x, targets = np.stack(x), np.asarray(targets)
        old = self.actor.action_logits(torch.from_numpy(x))[:, 1].argmax(-1).numpy()
        slots = rng.sample(range(n), len(x))
        states = np.zeros((n, INPUTS), np.float32)
        controls = np.full((n, 8), -1, np.int64)
        states[slots], controls[slots, 1] = x, np.where(old == targets, -1, targets)
        return states, controls
