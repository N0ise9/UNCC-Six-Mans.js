"""Compare frozen batched inference with actual CPU sparring decisions."""
from dataclasses import astuple
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from gpu_rival import Rival
from neural_sparring import NextoTeam, _opponent
from policy import HOME
from simulation import Simulation


SOURCE = Path(os.environ.get("NORM_TEST_NEXTO", HOME / "sparring" / "nexto"))


class _Capture(NextoTeam):
    def _inputs(self, frame):
        self.views = super()._inputs(frame)
        return self.views


def _cases(size):
    """Capture both colors and more than one frame of the CPU action history."""
    sim = Simulation(9764, size, reference=True)
    teams = [_Capture(SOURCE, sim, range(i, 2*size, 2)) for i in (0, 1)]
    for start in ("kickoff", "midfield"):
        sim.reset(start)
        rows, picks = [], []
        for tick in range(4):
            commands = [None] * (2*size)
            for side, team in enumerate(teams):
                frames = [sim.neural_frame(i) for i in team.slots]
                moves = team(frames, tick == 0)
                rows.append(team.views)
                picks.extend(astuple(move) for move in moves)
                commands[side::2] = moves
            if sim.step_neural(*commands):
                raise AssertionError("Unexpected early goal in reference case")
        views = tuple(torch.cat(parts) for parts in zip(*rows))
        yield views, torch.tensor(picks, dtype=torch.float32)


class RivalTests(unittest.TestCase):
    def test_rejects_unverified_source(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "nexto_obs.py").write_text("invalid")
            with self.assertRaisesRegex(ValueError, "Unexpected nexto_obs.py"):
                Rival(tmp, "cpu")

    @unittest.skipUnless(SOURCE.is_dir(), "Local frozen opponent unavailable")
    def test_cpu_single_and_batched_seats(self):
        rival = Rival(SOURCE, "cpu")
        _, cpu, _, _ = _opponent(SOURCE.resolve())
        self.assertIsNot(cpu.net.earl, rival.encoder)
        self.assertFalse(any(p.requires_grad for p in rival.encoder.parameters()))
        for size in (1, 2, 3):
            for views, expected in _cases(size):
                for batch in (1, len(expected)):
                    query = tuple(x[:batch] for x in views)
                    torch.testing.assert_close(rival.scores(query), cpu(query)[0], atol=5e-5, rtol=1e-5)
                    torch.testing.assert_close(rival.pick(query), expected[:batch], atol=0, rtol=0)
                with self.assertRaises(ValueError):
                    rival.pick((views[0], views[1], views[2][:, :-1]))

    @unittest.skipUnless(SOURCE.is_dir() and torch.cuda.is_available(), "CUDA and local opponent required")
    def test_cuda_graph_replays_changed_frames_without_mutating_cpu_reference(self):
        _, cpu, _, _ = _opponent(SOURCE.resolve())
        with torch.cuda.stream(torch.cuda.Stream()):
            rival = Rival(SOURCE, "cuda")
            self.assertEqual(next(cpu.parameters()).device.type, "cpu")
            for size in (1, 2, 3):
                with self.subTest(size=size):
                    before, after = _cases(size)
                    self.assertFalse(torch.equal(before[1], after[1]))
                    inputs = tuple(x.cuda() for x in before[0])
                    for _ in range(3):
                        rival.pick(inputs)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        picks = rival.pick(inputs)
                    for views, expected in (before, after, before):
                        for dst, src in zip(inputs, views):
                            dst.copy_(src)
                        graph.replay()
                        self.assertTrue(picks.is_contiguous())
                        self.assertFalse(picks.requires_grad)
                        torch.testing.assert_close(picks.cpu(), expected, atol=0, rtol=0)
                        torch.testing.assert_close(rival.scores(inputs).cpu(), cpu(views)[0],
                                                   atol=1e-4, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
