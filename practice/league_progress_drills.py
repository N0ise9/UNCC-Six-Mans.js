"""Evaluate one immutable driver without occupying a trainer or exam lane."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
import subprocess
import sys


def _evaluate():
    if os.name != "nt":
        os.nice(10)
    import torch
    from league_design_check import drills

    torch.set_num_threads(1)
    snapshot = torch.load(BytesIO(sys.stdin.buffer.read()), map_location="cpu", weights_only=True)
    with torch.no_grad():
        scores = drills(snapshot, pace=True)
    print(json.dumps([snapshot["update"], scores], allow_nan=False))


def _collect(child, payload, update):
    with child:
        try:
            data, error = child.communicate(payload, timeout=240)
        except BaseException:
            child.kill()
            child.communicate()
            raise
        if child.returncode:
            reason = error.decode(errors="replace").strip().splitlines()
            raise RuntimeError(f"Driving test failed ({child.returncode})" +
                               (" " + reason[-1][:160] if reason else ""))
        got, scores = json.loads(data.splitlines()[-1])
        if got != update:
            raise ValueError("Driving test returned a different driver")
        return update, scores


class DrillWorker:
    """Poll once for each submitted update. A pending result also counts as busy.

    The I/O thread is reusable. Release the entire CPU runner between tests
    so Windows can reclaim Torch's committed memory for the match workers.
    """

    def __init__(self):
        self.executor = self.child = self.pending = None

    @property
    def busy(self):
        return self.pending is not None

    def submit(self, frozen_packet):
        from academy_workers import league_capacity
        import torch

        if self.busy:
            raise RuntimeError("A driving test is already pending")
        update = frozen_packet["update"]
        if type(update) is not int or update < 0:
            raise ValueError("Invalid driving test update")
        league_capacity(1)
        # packet() copies the design but still borrows the template tensors.
        # Serialize now. No aliases, shared storage, or checkpoint files.
        stream = BytesIO()
        torch.save(frozen_packet, stream)
        if self.executor is None:
            self.executor = ThreadPoolExecutor(1, thread_name_prefix="progress-drills")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        executable, flags = sys.executable, 0
        if os.name == "nt":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
            # Follow multiprocessing's Windows venv launch. The redirector
            # otherwise retains the process handle and killing it on pause
            # leaves the real interpreter running with both pipes open.
            if sys.prefix != sys.base_prefix:
                executable = sys._base_executable
                env["__PYVENV_LAUNCHER__"] = sys.executable
        child = subprocess.Popen(
            [executable, "-B", __file__], creationflags=flags, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.pending = self.executor.submit(_collect, child, stream.getvalue(), update)
        except BaseException:
            with child:
                child.kill()
            raise
        self.child = child

    def poll(self):
        if not self.busy or not self.pending.done():
            return None
        result = self.pending
        self.pending = self.child = None
        return result.result()

    def close(self):
        if self.child is not None and self.child.poll() is None:
            self.child.kill()
        if self.executor:
            self.executor.shutdown(wait=True)
        self.executor = self.child = self.pending = None


if __name__ == "__main__":
    _evaluate()
