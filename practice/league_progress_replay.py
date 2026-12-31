"""Repeatable diagnostics on the same nine held-out games, independent of practice."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import islice
import re

import torch

from league_design_lessons import batches
from league_large_accuracy import LargeAccuracy
from league_replay import DecoderPool, READER, held_out, stream


_MODES = {1: 3, 2: 3, 3: 3}
_MAX_SCAN = 1024
# Namespaces the decoded game bytes. Keep the same games across control
# realignments. The checkpoint migration separately versions their scores.
_SCHEMA = b"large-replay-targets-v1"


def _pin(key, frames):
    # A game can have several recordings. Bind the exact decoded observations,
    # including decoder changes, without writing any recording to the checkpoint.
    digest = sha256(_SCHEMA)
    digest.update(frames)
    return key + ":" + digest.hexdigest()


class ReplayBenchmark:
    """Keep decoded packets in RAM. Only the anonymous pins need to be saved."""

    def __init__(self, home, keys=None, *, exclude=()):
        self.home = home
        self.keys = list(keys) if keys is not None else []
        # Exclude the entire game, including any alternate recording.
        self.excluded = {pin[:64] for pin in exclude}
        self._frames = ()
        if self.keys and (
                len(self.keys) != sum(_MODES.values())
                or any(not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}:[0-9a-f]{64}", pin)
                       or not held_out(pin[:64]) or pin[:64] in self.excluded for pin in self.keys)
                or len({pin[:64] for pin in self.keys}) != len(self.keys)):
            raise ValueError("Invalid progress benchmark replay keys")

    def load(self):
        if self._frames:
            return
        pinned = {pin[:64]: pin for pin in self.keys}
        found, counts = {}, Counter()
        # The corpus interleaves modes and ranks in a stable shuffled order.
        # Bound reads even if a source goes missing or lacks an entire mode.
        with closing(stream(self.home)) as games, DecoderPool(READER, 1) as reader:
            for _, key, _, data in islice(games, _MAX_SCAN):
                if (not data or key in found or key in self.excluded or not held_out(key)
                        or (pinned and key not in pinned)):
                    continue
                frames = reader.decode(data)
                if frames is None or not 900 <= len(frames) <= 24000 or frames[-1, 0]-frames[0, 0] < 90:
                    continue
                mode = int(frames[0, 1])
                if counts[mode] >= _MODES[mode]:
                    continue
                pin = _pin(key, frames)
                if pinned and pin != pinned[key]:
                    continue
                found[key] = pin, frames
                counts[mode] += 1
                if counts == _MODES:
                    break
        if counts != _MODES:
            if pinned:
                raise FileNotFoundError("Could not reproduce all nine pinned progress games")
            raise FileNotFoundError("Progress requires three held-out games in each mode")
        # Commit only complete panels. Maintain the original order even when
        # archive membership changes the stream order on a subsequent start.
        self.keys = self.keys or [pin for pin, _ in found.values()]
        self._frames = tuple(found[pin[:64]][1] for pin in self.keys)

    @torch.no_grad()
    def measure(self, student, inverse):
        """Use the learner's native validation path and separate counters."""
        self.load()
        model, device = student.model, student.bias.device
        accuracy = LargeAccuracy()
        training = [(layer, layer.training) for layer in model.modules()]
        try:
            model.eval()
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                for frames in self._frames:
                    totals = torch.zeros(accuracy.width, device=device)
                    for batch in batches(frames, device, inverse, large=True, validation=True):
                        totals += accuracy.measure(model, batch, student.bias)
                        del batch
                    accuracy.rows.append(totals.tolist())
        finally:
            # Preserve deliberately frozen submodules as well as the root.
            for layer, was_training in training:
                layer.training = was_training
        return accuracy.result()
