"""One GPU launch for the replay control, trajectory and tactical targets."""
import torch

from league_imitation import _targets
from league_reconstruction import reconstruct


def _build(rows, inverse):
    actions, future, play = _targets(rows, infer_air=False)
    actions = reconstruct(rows, actions, inverse=inverse)
    return actions, future, play


class _Graph:
    """One bounded capture per roster, for the frozen inverse model only."""
    capacity = 12288

    def __init__(self, rows, inverse):
        self.owner = torch.cuda.current_stream(rows.device)
        self.inverse = inverse
        self.enabled = inverse is not None and inverse.enabled
        self.rows = rows.new_zeros(self.capacity, rows.shape[1])
        stream = torch.cuda.Stream(rows.device)
        stream.wait_stream(self.owner)
        with torch.cuda.stream(stream):
            _build(self.rows, inverse)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.results = _build(self.rows, inverse)
        self.owner.wait_stream(stream)

    def run(self, rows):
        n = len(rows)
        self.rows[:n].copy_(rows)
        if n < self.capacity:
            # Repeating the final packet preserves clamped future positions
            # and gives the last real decision no valid next command. Zero
            # only dodge in the tail. A held dodge on a zero-duration copy
            # would otherwise look like a new torque event to _flight_mask.
            self.rows[n:].copy_(rows[-1:])
            self.rows[n:, 16+20::21].zero_()
        self.graph.replay()
        return tuple(result[:n].clone() for result in self.results)


_GRAPHS = {}


@torch.no_grad()
def targets(rows, inverse=None):
    if (not rows.is_cuda or rows.dtype != torch.float32 or
            not 256 <= len(rows) <= _Graph.capacity):
        return _build(rows, inverse)
    key = rows.device, rows.shape[1]
    graph = _GRAPHS.get(key)
    if graph is not None:
        if graph.owner != torch.cuda.current_stream(rows.device):
            return _build(rows, inverse)
        if graph.inverse is inverse and graph.enabled == (inverse is not None and inverse.enabled):
            return graph.run(rows)
        # The graph reads the original ensemble's parameter addresses.
        # A new run or a changed validation gate needs a fresh capture.
        del _GRAPHS[key], graph
    if key not in _GRAPHS and torch.cuda.mem_get_info(rows.device)[0] >= 2 * 2**30:
        try:
            _GRAPHS[key] = _Graph(rows, inverse)
        except (RuntimeError, NotImplementedError, MemoryError):
            _GRAPHS[key] = None
        if _GRAPHS[key] is not None:
            return _GRAPHS[key].run(rows)
    return _build(rows, inverse)
