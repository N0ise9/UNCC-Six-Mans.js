"""Windows CUDA bridge. All buffers stay on the creating CUDA stream."""
import ctypes as ct
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from simulation import write_field

LIBRARY = Path(__file__).resolve().parent / ".local/rgbuild/norm_gpu_v3.dll"
if not LIBRARY.is_file():
    LIBRARY = LIBRARY.with_name("norm_gpu_v2.dll")
if not LIBRARY.is_file():
    LIBRARY = LIBRARY.with_name("norm_gpu.dll")


def _load():
    if not LIBRARY.is_file():
        raise RuntimeError("Build the optional GPU simulator with gpu_native/build.py first")
    dll = ct.CDLL(str(LIBRARY))
    ptr = ct.c_void_p
    dll.norm_create.argtypes = (ct.POINTER(ptr), ct.c_char_p, ct.c_int, ct.c_int, ct.c_uint64, ptr, ptr)
    dll.norm_step.argtypes = (ptr,) * 4
    if hasattr(dll, "norm_half_step"):
        dll.norm_half_step.argtypes = (ptr, ptr, ptr, ct.c_int, ptr)
        dll.norm_half_step.restype = ct.c_char_p
    dll.norm_reset.argtypes = (ptr,) * 5
    if hasattr(dll, "norm_load"):
        dll.norm_load.argtypes = (ptr, ptr, ptr, ct.c_uint64, ptr)
        dll.norm_load.restype = ct.c_char_p
    if hasattr(dll, "norm_load_device"):
        dll.norm_load_device.argtypes = (ptr, ptr, ptr, ct.c_uint64, ptr)
        dll.norm_load_device.restype = ct.c_char_p
    if hasattr(dll, "norm_bind_touch_tick"):
        dll.norm_bind_touch_tick.argtypes = (ptr, ptr)
        dll.norm_bind_touch_tick.restype = ct.c_char_p
    if hasattr(dll, "norm_bind_events"):
        dll.norm_bind_events.argtypes = (ptr, ptr)
        dll.norm_bind_events.restype = ct.c_char_p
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
        self.touch_tick = torch.zeros_like(self.touched) if hasattr(self.dll, "norm_bind_touch_tick") else None
        self._probe = None
        self._screen = None
        self._midpoint = False
        self.handle = ct.c_void_p()
        with TemporaryDirectory() as tmp:
            mesh = write_field(tmp)
            _check(self.dll.norm_create(ct.byref(self.handle), bytes(mesh), n, c, seed,
                                        self._buffer.data_ptr(), self.stream.cuda_stream))
        if self.touch_tick is not None:
            _check(self.dll.norm_bind_touch_tick(self.handle, self.touch_tick.data_ptr()))
        self.events = None
        if hasattr(self.dll, "norm_bind_events"):
            # Demos given/taken, opposing bumps, gained boost, directional
            # flip started, supersonic and used boost in this interval.
            self.events = self.cars.new_zeros(n, c, 7)
            _check(self.dll.norm_bind_events(self.handle, self.events.data_ptr()))

    def _pointer(self, tensor, dtype, shape):
        if not self.handle or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use open fields on their creating CUDA stream")
        if (tensor.dtype != dtype or tensor.device != self.device
                or tensor.shape != shape or not tensor.is_contiguous()):
            raise ValueError(f"Expected a contiguous {dtype} tensor of shape {shape} on {self.device}")
        return tensor.data_ptr()

    def step(self, controls):
        """Advance eight 120 Hz ticks. Read the views before issuing a restart."""
        self._require_boundary()
        ptr = self._pointer(controls, torch.float32, (self.n, self.c, 8))
        _check(self.dll.norm_step(self.handle, self._buffer.data_ptr(), ptr, self.stream.cuda_stream))

    def _require_boundary(self):
        if self._midpoint:
            raise RuntimeError("Finish the second half of the control interval first")

    def half_step(self, controls, second: bool):
        """Advance four physics ticks. Pair False then True, including in a graph.

        Read the midpoint before issuing the second command. The final views
        retain touches and first-contact timing across all eight ticks.
        """
        if not hasattr(self.dll, "norm_half_step"):
            raise RuntimeError("Rebuild the GPU simulator for four-tick controls")
        if type(second) is not bool or second != self._midpoint:
            raise ValueError("Use half_step(..., False) then half_step(..., True)")
        ptr = self._pointer(controls, torch.float32, (self.n, self.c, 8))
        _check(self.dll.norm_half_step(self.handle, self._buffer.data_ptr(), ptr,
                                       second, self.stream.cuda_stream))
        self._midpoint = not second

    def reset(self, commands, seeds):
        """0 continues, 1 restarts after a goal, 2 starts a new match."""
        self._require_boundary()
        ptr = self._pointer(commands, torch.uint8, (self.n,))
        keys = self._pointer(seeds, torch.int64, (self.n,))
        _check(self.dll.norm_reset(self.handle, self._buffer.data_ptr(), ptr, keys, self.stream.cuda_stream))

    def load(self, starts, seed):
        """Replace all arenas from fresh, grounded CPU starts between CUDA graph replays."""
        self._require_boundary()
        if not self.handle or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Use open fields on their creating CUDA stream")
        if not hasattr(self.dll, "norm_load"):
            raise RuntimeError("Rebuild the GPU simulator with gpu_native/build.py for Academy starts")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare competitive starts outside CUDA graph capture")
        if (not torch.is_tensor(starts) or starts.device.type != "cpu" or starts.dtype != torch.float32
                or starts.shape != (self.n, 9 + 19*self.c) or not starts.is_contiguous()
                or not torch.isfinite(starts).all() or type(seed) is not int or seed < 0):
            raise ValueError("Invalid initial GPU field states")
        _check(self.dll.norm_load(self.handle, self._buffer.data_ptr(), starts.data_ptr(),
                                  seed & ((1 << 64)-1), self.stream.cuda_stream))

    def load_device(self, starts, seed):
        """Install generated GPU starts on this stream without a host round trip."""
        self._require_boundary()
        if not hasattr(self.dll, "norm_load_device"):
            raise RuntimeError("Rebuild the GPU simulator for device-generated starts")
        if type(seed) is not int or seed < 0 or not torch.is_tensor(starts):
            raise ValueError("Invalid device start")
        ptr = self._pointer(starts, torch.float32, (self.n, 9 + 19*self.c))
        _check(self.dll.norm_load_device(self.handle, self._buffer.data_ptr(), ptr,
                                         seed & ((1 << 64)-1), self.stream.cuda_stream))

    def probe(self, count):
        """Reuse a separate batch for passive-control checks, releasing it with this one."""
        if self._probe is None or self._probe.n != count:
            if self._probe is not None:
                self._probe.__exit__(None, None, None)
            self._probe = Fields(count, 1, 71)
        return self._probe

    def passive_contacts(self):
        """Run three seconds of coast, throttle and boost in equal thirds."""
        if self.c != 2 or self.n % 3:
            raise ValueError("Use three equal batches of solo probe cars")
        n = self.n//3
        if self._screen is None:
            actions = self.cars.new_zeros((self.n, 2, 8))
            actions[n:, 0, 0] = 1.
            actions[2*n:, 0, 6] = 1.
            touched = torch.zeros_like(self.touched[:, 0], dtype=torch.bool)
            graph = None
            if self.stream != torch.cuda.default_stream(self.device):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.stream):
                    for _ in range(5):
                        self.step(actions)
                        touched.logical_or_(self.touched[:, 0].bool())
            self._screen = actions, touched, graph
        actions, touched, graph = self._screen
        touched.zero_()
        if graph is None:
            for _ in range(45):
                self.step(actions)
                touched.logical_or_(self.touched[:, 0].bool())
        else:
            for _ in range(9):
                graph.replay()
        return touched.view(3, n).any(0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self._probe is not None:
            self._probe.__exit__(*args)
            self._probe = None
        if self.handle:
            try:
                self.stream.synchronize()
            finally:
                self._screen = None
                handle, self.handle = self.handle, None
                _check(self.dll.norm_destroy(handle))
