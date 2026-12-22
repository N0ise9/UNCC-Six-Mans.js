"""Rehearse specific lost skills using wins by the approved driver for this mode."""
from collections import OrderedDict, deque
from itertools import islice, zip_longest
from random import Random

import numpy as np
import torch

from arena import Controls
from neural_features import CHANNELS, labels
from neural_model import Agent, NeuralTeam
from neural_play import ScriptedTeam
from neural_trials import _play, reset_skill, run_skill, skill_success
from simulation import Simulation


SKILLS = ("ground", "recovery", "wall")
RETENTION = ("recovery", "aerial", "recovery", "wall")
RECENT_CHECKS = 8
FOCUS_MINIMUM = 3


def _rounds(paths, rng):
    """Visit each path once per round, without reusing a decision."""
    rng.shuffle(paths)
    deck = [(x, y, rng.randrange(len(x))) for x, y in paths]
    for offset in range(max(len(x) for x, _ in paths)):
        for x, y, start in deck:
            if offset < len(x):
                i = (start + offset) % len(x)
                yield x[i], y[i]


def _size_round(sizes, skill, recent):
    """One turn per mode, plus at most one for repeated verified losses."""
    return list(sizes) + [size for size in sizes if sum(recent[size, skill]) >= FOCUS_MINIMUM]


def _turns(decks, order):
    """Repeated turns share one iterator, never repeating a decision."""
    for group in zip_longest(*(decks.get(key, ()) for key in order)):
        yield from (row for row in group if row is not None)


def _retained_rounds(lessons, recent, rng):
    """Reserve turns for scarce skills. Redistribute only exhausted turns."""
    groups = {}
    for (size, skill), bank in lessons.items():
        if bank:
            groups.setdefault(skill, {})[size] = _rounds(list(bank.values()), rng)
    decks = {}
    for skill, modes in groups.items():
        sizes = _size_round(modes, skill, recent)
        rng.shuffle(sizes)
        decks[skill] = _turns(modes, sizes)
    return _turns(decks, RETENTION)


def _target(frame, command, *, retention=None):
    """Keep the controls which can actually influence this car."""
    y = labels({key: getattr(command, key) for key in CHANNELS})
    if frame.me.grounded:
        if retention == "recovery":
            return None
        if not command.jump:
            y[2:5] = [-1] * 3
    else:
        y[1] = y[7] = -1
        if retention:
            # A held throttle alone teaches nothing about aiming a flight.
            y[0] = -1
        if retention == "recovery":
            y[5:] = [-1] * 3
        if frame.flip_available is False:
            y[5] = -1
    if frame.me.boost <= 0:
        y[6] = -1
    if any(v in (0, 2) for v in y[:5]) or 1 in y[5:]:
        return y
    return None


class _Capture:
    """Keep the exact input, including the player's own action history."""
    def __init__(self, agent):
        self.agent = agent

    def action_logits(self, x):
        self.row = x.numpy()[0]
        return self.agent.action_logits(x)


class _Driver:
    """Run just the measured seat through normal, uncued match inference."""
    def __init__(self, agent, slot, *, record=False, retention=None):
        self.seat = slot // 2
        if record:
            agent = _Capture(agent)
        self.player = NeuralTeam(agent) if agent is not None else None
        self.mates = ScriptedTeam("control")
        self.path = [] if record else None
        self.retention = retention

    def __call__(self, frames, reset):
        index = self.seat
        frame = frames[index]
        command = self.player([frame], reset)[0] if self.player else Controls()
        if self.path is not None:
            target = _target(frame, command, retention=self.retention)
            if target is not None:
                self.path.append((self.player.agent.row, target))
        actions = self.mates(frames[:index] + frames[index+1:], reset)
        actions.insert(index, command)
        return actions


def _coasts(size, seed, slot, skill, level, style, check):
    """Retest the same start without requiring active inputs for the idle car."""
    sim = Simulation(seed, size, reference=True)
    reset_skill(sim, size, slot, skill, Random(seed), level, approaches=True)
    start = sim.frame(slot)
    idle, rival = _Driver(None, slot), ScriptedTeam(style)
    teams = (rival, idle) if slot % 2 else (idle, rival)
    steps = 180 if skill == "recovery" else 210
    for _, _, hits in _play(sim, size, teams, check, steps):
        if skill_success(skill, start, sim.frame(slot), hits[slot]):
            return True
        if skill != "recovery" and any(hits):
            break
    return False


class Repairs:
    """Keep a bounded, in-memory bank of verified corrections for each mode."""
    def __init__(self, *, retention=False):
        self.teachers = {}
        self.lessons = {}
        self.actor = None
        self.retention = retention
        self.turn = 0
        self.recent = {}
        self.rotations = {}

    def register(self, size, generation, weights):
        """Called with a validated per-mode state from approved_checkpoint."""
        if size not in (1, 2, 3):
            raise ValueError("Invalid team size")
        if size in self.teachers and self.teachers[size][0] == generation:
            return
        teacher = Agent().eval()
        teacher.load_state_dict(weights)
        self.teachers[size] = generation, teacher
        self.rotations.clear()
        for skill in dict.fromkeys(RETENTION) if self.retention else SKILLS:
            self.lessons[size, skill] = OrderedDict()
            if self.retention:
                self.recent[size, skill] = deque(maxlen=RECENT_CHECKS)

    @torch.inference_mode()
    def compare(self, actor, rng, counts, check):
        """Try a fresh training start. Only a failed attempt needs a rematch."""
        if not self.teachers:
            return
        # This CPU copy is refreshed in place before each generation.
        self.actor = actor
        if self.retention:
            cycle = self.turn // len(self.teachers)
            skill = RETENTION[cycle % len(RETENTION)]
            if not self.rotations.get(skill):
                self.rotations[skill] = deque(_size_round(self.teachers, skill, self.recent))
            size = self.rotations[skill].popleft()
            self.turn += 1
        else:
            size = rng.choice(tuple(self.teachers))
            skill = rng.choice(SKILLS)
        slot = rng.randrange(2 * size)
        # Training seeds never include the held-out assessment bit.
        seed = rng.getrandbits(63)
        level = rng.uniform(.1, 1.)
        style = rng.choice(("aggressive", "defensive", "control"))

        def attempt(player):
            return run_skill(size, seed, slot, skill, player, ScriptedTeam(style),
                             stop=check, difficulty=level, strict=True)

        def finish(result=None):
            if self.retention:
                self.recent[size, skill].append(result == "verified")
            for kind in ("compared", result) if result else ("compared",):
                counts["repair_" + kind] += 1
                counts[f"repair_{size}_{skill}_{kind}"] += 1

        if attempt(_Driver(actor, slot)):
            return finish("student")
        driver = _Driver(self.teachers[size][1], slot, record=True,
                         retention=skill if self.retention else None)
        success = attempt(driver)
        # A single pulse followed by coasting cannot supply a lesson.
        passive = self.retention and success and (
            len(driver.path) < 2 or _coasts(size, seed, slot, skill, level, style, check))
        if passive:
            return finish("passive")
        if not success or not driver.path:
            return finish()
        # Don't reward passive repetitions of controls the learner already
        # chooses. Re-evaluate it on the teacher's trajectory, even if their
        # positions diverged after the first decision.
        x, y = zip(*driver.path)
        x, y = np.stack(x), np.asarray(y, dtype=np.int64)
        predicted = actor.action_logits(torch.from_numpy(x)).argmax(-1).numpy()
        changed = np.any((y >= 0) & (y != predicted), axis=1)
        bank = self.lessons[size, skill]
        if changed.any() and seed not in bank:
            bank[seed] = x[changed], y[changed]
            if len(bank) > 32:
                bank.popitem(last=False)
            counts["repair_frames"] += int(changed.sum())
            return finish("verified")
        finish()

    @torch.inference_mode()
    def sample(self, n, rng):
        """Draw across distinct successes so a long recovery cannot dominate."""
        paths = [path for bank in self.lessons.values() for path in bank.values()]
        if n <= 0 or len(paths) < 8 or sum(len(x) for x, _ in paths) < 48:
            return None
        rows = _retained_rounds(self.lessons, self.recent, rng) if self.retention else _rounds(paths, rng)
        x, y = map(np.stack, zip(*islice(rows, n)))
        # Stop imitating solved controls. Revisit them only if they regress.
        # Mask empty rows so CUDA can reuse the graph even as the bank grows.
        if self.actor is not None:
            prediction = self.actor.action_logits(torch.from_numpy(x)).argmax(-1).numpy()
            y[prediction == y] = -1
        if self.retention and len(x) == n:
            return x, y
        slots = rng.sample(range(n), len(x))
        inputs = np.zeros((n, x.shape[1]), dtype=x.dtype)
        targets = np.full((n, y.shape[1]), -1, dtype=y.dtype)
        inputs[slots], targets[slots] = x, y
        return inputs, targets
