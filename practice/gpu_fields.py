"""Windows CUDA bridge. All buffers stay on the creating CUDA stream."""
import ctypes as ct
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from simulation import write_field

LIBRARY = Path(__file__).resolve().parent / ".local/rgbuild/norm_gpu.dll"


def _load():
    if not LIBRARY.is_file():
        raise RuntimeError("Build the optional GPU simulator with gpu_native/build.py first")
    dll = ct.CDLL(str(LIBRARY))
    ptr = ct.c_void_p
    dll.norm_create.argtypes = (ct.POINTER(ptr), ct.c_char_p, ct.c_int, ct.c_int, ct.c_uint64, ptr, ptr)
    dll.norm_step.argtypes = (ptr,) * 4
    dll.norm_reset.argtypes = (ptr,) * 5
    dll.norm_destroy.argtypes = (ptr,)
    for func in (dll.norm_create, dll.norm_step, dll.norm_reset, dll.norm_destroy):
        func.restype = ct.c_char_p
    return dll


def _check(message):
    if message:
        raise RuntimeError(message.decode(errors="replace"))


class Fields:
    """One homogeneous batch of Soccar games, blue slots first, then orange."""
    def __init__(self, count, team_size, seed):
        if not 1 <= count <= 4096 or team_size not in (1, 2, 3):
            raise ValueError("Expected 1–4096 fields with teams of 1, 2 or 3")
        self.dll = _load()
        self.stream = torch.cuda.current_stream()
        self.device = self.stream.device
        self.n, self.c = n, c = count, 2 * team_size
        sizes = [n*c*19, n*9, n*34, n*2, n*c, n*c]
        self._buffer = torch.empty(sum(sizes), dtype=torch.float32, device=self.device)
        cars, ball, pads, scores, touched, pedal = self._buffer.split(sizes)
        self.cars = cars.view(n, c, 19)
        self.ball = ball.view(n, 9)
        self.pads = pads.view(n, 34)
        self.scores = scores.view(n, 2)
        self.touched = touched.view(n, c)
        self.pedal = pedal.view(n, c)
        self.handle = ct.c_void_p()
        with TemporaryDirectory() as tmp:
            mesh = write_field(tmp)
            _check(self.dll.norm_create(ct.byref(self.handle), bytes(mesh), n, c, seed,
                                        self._buffer.data_ptr(), self.stream.cuda_stream))

    def _pointer(self, tensor, dtype, shape):
        if not self.handle or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use open fields on their creating CUDA stream")
        if (tensor.dtype != dtype or tensor.device != self.device
                or tensor.shape != shape or not tensor.is_contiguous()):
            raise ValueError(f"Expected a contiguous {dtype} tensor of shape {shape} on {self.device}")
        return tensor.data_ptr()

    def step(self, controls):
        """Advance eight 120 Hz ticks. Read the views before issuing a restart."""
        ptr = self._pointer(controls, torch.float32, (self.n, self.c, 8))
        _check(self.dll.norm_step(self.handle, self._buffer.data_ptr(), ptr, self.stream.cuda_stream))

    def reset(self, commands, seeds):
        """0 continues, 1 restarts after a goal, 2 starts a new match."""
        ptr = self._pointer(commands, torch.uint8, (self.n,))
        keys = self._pointer(seeds, torch.int64, (self.n,))
        _check(self.dll.norm_reset(self.handle, self._buffer.data_ptr(), ptr, keys, self.stream.cuda_stream))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.handle:
            try:
                self.stream.synchronize()
            finally:
                handle, self.handle = self.handle, None
                _check(self.dll.norm_destroy(handle))
