"""Compact read-only activations from a main control pass. No policy weights."""
from base64 import b64encode

import numpy as np


ATTENTION = (6 + 34 + 32)*4
WIDTH = ATTENTION + 1024 + 512 + 192 + 72*128 + 192 + 512 + 4*1536 + 13 + 40 + 128 + 1
MEMORY_ATTENTION = 4*4
MEMORY_WIDTH = MEMORY_ATTENTION + 4*32 + 64 + 4*128 + 64 + 512


def planning(activity, supervision=None):
    """Optional extension for the deployed plan and training-only decoders."""
    if "plan" not in activity:
        return None
    prob, hidden = activity["plan"], activity["combined"]
    if isinstance(prob, np.ndarray):
        values = np.concatenate((prob, hidden))[None]
    else:
        import torch
        parts = [prob, hidden]
        if supervision is not None:
            parts.append(supervision)
        values = torch.cat(parts, -1).cpu().numpy()
    if values.shape[1] != (560 if supervision is None else 756) or not np.isfinite(values).all():
        raise ValueError("Invalid plan activity")
    packed = np.empty(values.shape, np.uint8)
    packed[:, :48] = np.rint(np.clip(values[:, :48], 0., 1.)*255.)
    a = values[:, 48:]
    packed[:, 48:] = np.rint(a/(1.+np.abs(a))*127.).astype(np.int8).view(np.uint8)
    return [b64encode(row).decode("ascii") for row in packed]


def _pack(rows, attention):
    packed = np.empty(rows.shape, dtype=np.uint8)
    packed[:, :attention] = np.rint(rows[:, :attention]*255.)
    a = rows[:, attention:]
    packed[:, attention:] = np.rint(a/(1.+np.abs(a))*127.).astype(np.int8).view(np.uint8)
    return [b64encode(row).decode("ascii") for row in packed]


def capture(activity, count=None):
    """Pack one NumPy decision or a batch of GPU decisions in the same order.

    Use unsigned bytes for attention probabilities and signed softsign bytes
    elsewhere. A single batched transfer avoids a GPU sync for every layer.
    """
    # The first three attention groups retain the original packet layout.
    # Memory has its own optional extension for both LAN and training.
    pools = activity["pools"][:3]
    parts = [weights for weights, _, _ in pools]
    parts.extend([activity["history"], activity["projection"], activity["queries"]])
    parts.extend(v for _, keys, values in pools for v in (keys, values))
    parts.extend([activity["context"], activity["narrow0"]])
    for i in range(4):
        parts.extend([activity[f"wide{i}"], activity[f"narrow{i+1}"]])
    parts.extend(activity[k] for k in ("actor", "offsets", "value", "estimate"))
    extended = len(activity["pools"]) == 4
    if extended:
        weights, keys, values = activity["pools"][3]
        parts.extend((weights, activity["memory"], activity["memoryQuery"], keys, values,
                      activity["memoryContext"], activity["memoryDelta"]))
    if count is None:
        rows = np.concatenate([v.reshape(-1) for v in parts])[None]
    else:
        import torch
        rows = torch.cat([v.reshape(count, -1) for v in parts], 1).cpu().numpy()
    if rows.shape[1] != WIDTH + (MEMORY_WIDTH if extended else 0) or not np.isfinite(rows).all():
        raise ValueError("Invalid large network trace")
    return (_pack(rows[:, :WIDTH], ATTENTION),
            _pack(rows[:, WIDTH:], MEMORY_ATTENTION) if extended else None)


def encode(activity, count=None):
    """Return just the original network channels."""
    return capture(activity, count)[0]
