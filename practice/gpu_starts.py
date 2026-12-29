"""Generate validated competitive Academy starts once before each GPU rollout."""
from functools import lru_cache
from numbers import Integral
from random import Random

import torch

from contested_starts import AREAS, reset
from simulation import Simulation


@lru_cache(maxsize=3)
def _template(size):
    # This arena only supplies initial states. No controls or physics steps
    # run on it, including between two seeds. The independent ground checks
    # inside contested_starts have their own arena.
    return Simulation(0, size)


def prepare(size, area, tier, seeds, sides):
    """Pack initial ball, then blue and orange cars in native field order."""
    if (type(size) is not int or size not in (1, 2, 3) or type(tier) is not int or not 1 <= tier <= 7
            or area not in AREAS or (area == "passing" and size == 1)
            or not len(seeds) or len(seeds) != len(sides)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in seeds)
            or any(isinstance(i, bool) or not isinstance(i, Integral) or i not in (0, 1) for i in sides)):
        raise ValueError("Expected one valid seed and side per competitive field")
    sim = _template(size)
    cars = sim._cars[::2] + sim._cars[1::2]
    starts = []
    for seed, side in zip(seeds, sides, strict=True):
        sim._random = Random(int(seed))
        reset(sim, area, int(side), tier)
        frame = sim.neural_frame(0)
        if frame.kickoff != (area == "kickoff") or any(wait for *_, wait in frame.pads):
            raise ValueError("Expected fresh start with all pads active")
        row = [*frame.ball, *frame.velocity, *frame.spin]
        for car in cars:
            state = car.get_state()
            if state.is_demoed or not state.is_on_ground or not state.has_flip_or_jump():
                raise ValueError("Only fresh grounded cars can start GPU Academy plays")
            basis = state.rot_mat
            for vector in (state.pos, state.vel, state.ang_vel, basis.forward, basis.right, basis.up):
                row.extend(vector.as_tuple())
            row.append(state.boost)
        starts.append(row)
    return torch.tensor(starts, dtype=torch.float32, device="cpu")


def load(fields, area, tier, seeds, sides):
    """Replace the complete batch in one native call. The match driver owns its history."""
    if len(seeds) != fields.n:
        raise ValueError("Supply one competitive start for every field")
    fields.load(prepare(fields.c//2, area, tier, seeds, sides), int(seeds[0]))
