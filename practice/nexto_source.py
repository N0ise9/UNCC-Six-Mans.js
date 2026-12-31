"""Verified Nexto files and observation conversion for RocketSim sparring."""
from hashlib import sha256
from io import BytesIO
from types import ModuleType

import numpy as np

from arena import Controls


# Published RLGym release, for local non-commercial practice. No third-party
# code or weights are shipped. The installed native LAN bot is left alone.
# Upstream revision 2e6ed7d6ed2b352e8ff529d4a12a0c9c70c28cca
NEXTO_FILES = {
    "agent.py": "af5e20b5741d58da2c12d769cb72c74590653f25fda3243cef73fe7127fe61bd",
    "nexto_obs.py": "7247046d836059ab4428fb8f08968af1a977cf3228f1462a0235cd7a825362b0",
    "nexto-model.pt": "bf5343b5eeacac6bf7cdb75dac4a5c14ba0f94d820eae75f00a211b6119d69fa",
}


def verified_source(folder, name):
    expected = NEXTO_FILES[name]
    with (folder / name).open("rb") as stream:
        data = stream.read(2_000_001)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected {name}; use the pinned upstream revision.")
    return BytesIO(data) if name.endswith(".pt") else data.decode("utf-8")


def vendor(folder):
    """Load only the verified local Nexto builder, action table and model."""
    import torch
    obs = verified_source(folder, "nexto_obs.py").replace(
        "from rlgym_compat.common_values import BLUE_TEAM, ORANGE_TEAM\n"
        "from rlgym_compat.game_state import GameState, PlayerData",
        "BLUE_TEAM, ORANGE_TEAM = 0, 1\nGameState = PlayerData = object")
    agent = verified_source(folder, "agent.py")
    model = verified_source(folder, "nexto-model.pt")
    module = ModuleType("pinned_nexto_obs.py")
    exec(compile(obs, module.__name__, "exec"), module.__dict__)
    actions = ModuleType("pinned_Nexto_actions")
    exec(compile(agent, actions.__name__, "exec"), actions.__dict__)
    return module, actions.Agent, torch.jit.load(model, map_location="cpu").eval()


def pad_values(frame, positions):
    pads = {(round(x), round(y / 10), big): int(cool <= 0)
            for x, y, big, cool in frame.pads}
    return [pads[(round(x), round(y / 10), z > 72)] for x, y, z in positions]


def seat_order(sim, slot):
    return [slot, *(i for i in range(slot % 2, len(sim._cars), 2) if i != slot),
            *range(1 - slot % 2, len(sim._cars), 2)]


def translated(action):
    if np.shape(action) != (8,) or not np.isin(action[:5], (-1, 0, 1)).all() or not np.isin(action[5:], (0, 1)).all():
        raise ValueError("Invalid Nexto action")
    return Controls(*(float(x) for x in action[:5]), *(bool(x) for x in action[5:]))


def nexto_views(sim, frame, order, obs, quat):
    """Build the pinned driver's observation for every car in the given order."""
    encoded = [0, *frame.scores, *pad_values(frame, obs._boost_locations)]
    encoded += [*frame.ball, *frame.velocity, *frame.spin] * 2
    for i in order:
        b = sim._cars[i].get_state()
        r = b.rot_mat
        rot = np.asarray([v.as_tuple() for v in (r.forward, r.right, r.up)]).T
        state = [*b.pos.as_tuple(), *quat(rot), *b.vel.as_tuple(), *b.ang_vel.as_tuple()]
        encoded += [i, i % 2, *state, *state, 0, 0, 0, 0, 0,
                    int(b.is_demoed), int(b.is_on_ground), int(sim.frame(i).touched),
                    int(b.has_flip_or_jump()), b.boost / 100.]
    return obs.batched_build_obs(np.asarray(encoded)[None, :])
