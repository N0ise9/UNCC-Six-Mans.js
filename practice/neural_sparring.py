"""Optional frozen Nexto opponent for RocketSim. No LAN or checkpoint access."""
from functools import lru_cache
from pathlib import Path

import numpy as np


def available(folder):
    """Verify the local source without importing or executing any vendor files."""
    from neural_teacher_pilot import NEXTO_FILES, verified_source
    try:
        for name in NEXTO_FILES:
            verified_source(Path(folder), name)
    except (OSError, TypeError, ValueError):
        return False
    return True


@lru_cache(maxsize=1)
def _opponent(folder):
    # vendor() checks the bytes it actually loads, even after a successful
    # availability check. Never unpickle a user-selected checkpoint here.
    from neural_teacher_pilot import NEXTO_FILES, translated, vendor
    module, actions, model = vendor(folder, "Nexto", NEXTO_FILES)
    for param in model.parameters():
        param.requires_grad_(False)
    lookup = actions.make_lookup_table()
    lookup.setflags(write=False)
    return module, model, lookup, tuple(map(translated, lookup))


class NextoTeam:
    """One CPU inference for the selected RocketSim seats on a single side."""

    def __init__(self, folder, sim, slots):
        from neural_teacher_pilot import seat_order
        self.sim, self.slots = sim, tuple(slots)
        n = len(sim._cars)
        if (not self.slots or any(type(i) is not int or not 0 <= i < n for i in self.slots)
                or len(set(self.slots)) != len(self.slots) or len({i % 2 for i in self.slots}) != 1):
            raise ValueError("Supply distinct car slots from one team")
        module, self.model, self.lookup, self.controls = _opponent(Path(folder).resolve())
        self.obs = module.NextoObsBuilder()
        self.quat = module.rotation_to_quaternion
        self.previous = np.zeros((len(self.slots), 8), dtype=np.float32)
        self.order = np.asarray([seat_order(sim, i) for i in self.slots])
        self.rows = np.arange(len(self.slots))[:, None]

    def _inputs(self, frame):
        import torch
        from neural_teacher_pilot import nexto_views
        # Build all perspectives once, then give each driver the same entity
        # order as its single-seat counterpart (self, allies, opponents).
        n = self.order.shape[1]
        views = nexto_views(self.sim, frame, range(n), self.obs, self.quat)
        selected = [views[i] for i in self.slots]
        self.obs.add_actions(selected, self.previous)
        q, entities, mask = [np.concatenate(column, dtype=np.float32) for column in zip(*selected)]
        entities[:, :n] = entities[self.rows, self.order]
        mask[:, :n] = mask[self.rows, self.order]
        return tuple(map(torch.from_numpy, (q, entities, mask)))

    def __call__(self, frames, reset):
        # The lightweight Watch Norm player also imports the team classes
        # but does not load the training framework or this opponent.
        import torch
        if (len(frames) != len(self.slots)
                or any(f.me.id != self.sim.frame(i).me.id for i, f in zip(self.slots, frames))):
            raise ValueError("Supply one frame per controlled slot in order")
        if reset:
            self.previous.fill(0)
        with torch.inference_mode():
            output, _ = self.model(self._inputs(frames[0]))
            if output.shape != (len(self.slots), len(self.lookup)) or not torch.isfinite(output).all():
                raise ValueError("Unexpected Nexto output")
            picks = output.argmax(-1).numpy()
        self.previous[:] = self.lookup[picks]
        return [self.controls[pick] for pick in picks]
