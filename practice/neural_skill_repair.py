"""Rehearse specific lost skills using wins by the approved driver for this mode."""
from collections import OrderedDict
from itertools import islice

import numpy as np
import torch

from neural_features import CHANNELS, labels
from neural_model import Agent, NeuralTeam
from neural_play import ScriptedTeam
from neural_trials import run_skill


SKILLS = ("ground", "recovery", "wall")


def _rounds(paths, rng):
    """Visit each path once per round, without reusing a decision."""
    rng.shuffle(paths)
    deck = [(x, y, rng.randrange(len(x))) for x, y in paths]
    for offset in range(max(len(x) for x, _ in paths)):
        for x, y, start in deck:
            if offset < len(x):
                i = (start + offset) % len(x)
                yield x[i], y[i]


def _target(frame, command):
    """Keep the controls which can actually influence this car."""
    y = labels({key: getattr(command, key) for key in CHANNELS})
    if frame.me.grounded:
        if not command.jump:
            y[2:5] = [-1] * 3
    else:
        y[1] = y[7] = -1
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
    def __init__(self, agent, slot, *, record=False):
        self.seat = slot // 2
        self.player = NeuralTeam(_Capture(agent) if record else agent)
        self.mates = ScriptedTeam("control")
        self.path = [] if record else None

    def __call__(self, frames, reset):
        index = self.seat
        frame = frames[index]
        command, = self.player([frame], reset)
        if self.path is not None:
            target = _target(frame, command)
            if target is not None:
                self.path.append((self.player.agent.row, target))
        actions = self.mates(frames[:index] + frames[index+1:], reset)
        actions.insert(index, command)
        return actions


class Repairs:
    """Keep a bounded, in-memory bank of verified corrections for each mode."""
    def __init__(self):
        self.teachers = {}
        self.lessons = {}
        self.actor = None

    def register(self, size, generation, weights):
        """Called with a validated per-mode state from approved_checkpoint."""
        if size not in (1, 2, 3):
            raise ValueError("Invalid team size")
        if size in self.teachers and self.teachers[size][0] == generation:
            return
        teacher = Agent().eval()
        teacher.load_state_dict(weights)
        self.teachers[size] = generation, teacher
        for skill in SKILLS:
            self.lessons[size, skill] = OrderedDict()

    @torch.inference_mode()
    def compare(self, actor, rng, counts, check):
        """Try a fresh training start. Only a failed attempt needs a rematch."""
        if not self.teachers:
            return
        # This CPU copy is refreshed in place before each generation.
        self.actor = actor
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

        def count(kind):
            counts["repair_" + kind] += 1
            counts[f"repair_{size}_{skill}_{kind}"] += 1

        if attempt(_Driver(actor, slot)):
            count("compared")
            count("student")
            return
        driver = _Driver(self.teachers[size][1], slot, record=True)
        success = attempt(driver)
        count("compared")
        if not success or not driver.path:
            return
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
            count("verified")
            counts["repair_frames"] += int(changed.sum())

    @torch.inference_mode()
    def sample(self, n, rng):
        """Draw across distinct successes so a long recovery cannot dominate."""
        paths = [path for bank in self.lessons.values() for path in bank.values()]
        if n <= 0 or len(paths) < 8 or sum(len(x) for x, _ in paths) < 48:
            return None
        x, y = map(np.stack, zip(*islice(_rounds(paths, rng), n)))
        # Stop imitating solved controls. Revisit them only if they regress.
        # Mask empty rows so CUDA can reuse the graph even as the bank grows.
        if self.actor is not None:
            prediction = self.actor.action_logits(torch.from_numpy(x)).argmax(-1).numpy()
            y[prediction == y] = -1
        slots = rng.sample(range(n), len(x))
        inputs = np.zeros((n, x.shape[1]), dtype=x.dtype)
        targets = np.full((n, y.shape[1]), -1, dtype=y.dtype)
        inputs[slots], targets[slots] = x, y
        return inputs, targets
