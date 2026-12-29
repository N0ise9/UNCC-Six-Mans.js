"""Frozen inference for the existing locally verified sparring opponent."""
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from neural_sparring import _opponent


class Rival:
    """Map the pinned opponent's per-seat observations to its full-speed actions.

    Construct and warm up on the rollout stream before capturing a CUDA graph.
    The original CPU opponent remains in the shared cache, unmodified.
    """

    @torch.no_grad()
    def __init__(self, folder, device):
        _, model, table, _ = _opponent(Path(folder).resolve())
        net = model.net
        # The pinned TorchScript export explicitly moves the fixed action
        # table to CPU in forward(). Its learned embedding has no dependence
        # on the match. Evaluate it once with the verified CPU weights.
        actions = torch.tensor(table, dtype=torch.float32)
        embeddings = net.output.net(actions)
        if (actions.shape != (90, 8) or embeddings.ndim != 2 or len(embeddings) != len(actions)
                or not torch.isfinite(embeddings).all()):
            raise ValueError("Unexpected frozen opponent action table")
        self.lookup = actions.to(device)
        self.embeddings = embeddings.to(device)
        self.encoder = deepcopy(net.earl).eval().to(device)
        self.projection = deepcopy(net.output.emb_convertor).eval().to(device)

    @torch.no_grad()
    def scores(self, views):
        q, entities, mask = views
        if (q.ndim != 3 or q.shape[1:] != (1, 32) or not len(q)
                or entities.ndim != 3 or entities.shape[0] != len(q)
                or entities.shape[1] not in (37, 39, 41) or entities.shape[2] != 24
                or mask.shape != entities.shape[:2]
                or any(v.device != self.lookup.device or v.dtype != torch.float32 for v in views)):
            raise ValueError("Expected batched float32 opponent observations on the model device")
        encoded, _, _ = self.encoder(q, entities, mask)
        query = self.projection(encoded.relu())[:, 0]
        # Same dot product as the exported action head for its single query.
        return F.linear(query, self.embeddings)

    @torch.no_grad()
    def pick(self, views):
        """Return [seats, 8] float32 controls without a device-to-host read."""
        return self.lookup.index_select(0, self.scores(views).argmax(-1))
