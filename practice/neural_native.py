"""Optional local CPU accelerator for training observations. Run this file to build."""
import ctypes
from hashlib import sha256
from math import hypot
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


_HERE = Path(__file__).resolve().parent
_SOURCE = _HERE / "intercept.rs"
_MAX_CARS = 6
_VECTORS = struct.Struct("=7d")
_CAR = struct.Struct("=11d")
_HIT = struct.Struct("=11d")


def _target():
    suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    version = sha256(_SOURCE.read_bytes()).hexdigest()[:20]
    return _HERE / ".local" / "intercept" / ("race_" + version + suffix)


def _load():
    try:
        target = _target()
        if not target.is_file():
            return None
        function = ctypes.CDLL(str(target)).norm_race
        function.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        function.restype = ctypes.c_uint32
        return function
    except (OSError, AttributeError):
        return None


_kernel = _load()


def available():
    return _kernel is not None


def ensure_native():
    """Build once in the trainer, never in the LAN driver or simulation workers."""
    global _kernel
    if available():
        return True
    try:
        target = _target()
        target.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        rustc = env.get("RUSTC", "rustc")
        if os.name == "nt" and "LOCALAPPDATA" in env and "RUSTC" not in env:
            root = Path(env["LOCALAPPDATA"]) / "NormBuildTools" / "replay"
            bundled = root / "cargo" / "bin" / "rustc.exe"
            if bundled.is_file():
                rustc = str(bundled)
                env.update(CARGO_HOME=str(root / "cargo"), RUSTUP_HOME=str(root / "rustup"))
        # Source hashes allow a running LAN driver to keep a previous build
        # mapped. Publish the new binary only after linking has completed.
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            binary = Path(temp) / target.name
            subprocess.run([rustc, "--edition=2021", "--crate-type=cdylib", "-O", "-C", "panic=abort",
                            str(_SOURCE), "-o", str(binary)], check=True, timeout=60, env=env, cwd=temp,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            binary.replace(target)
    except (OSError, subprocess.SubprocessError):
        pass  # Missing toolchains and read-only installations use the Python estimates.
    _kernel = _load()
    return available()


def native_hits(cars, ball, velocity):
    """Return a whole field's estimates in one call or defer to Python."""
    kernel = _kernel
    if kernel is None or not 1 <= len(cars) <= _MAX_CARS:
        return None
    count = len(cars)
    inputs = ctypes.create_string_buffer(_VECTORS.size + count * _CAR.size)
    outputs = ctypes.create_string_buffer(count * _HIT.size)
    # Match Python's compensated hypot at the branch boundary. A one-ulp
    # difference around 2400 otherwise changes every subsequent flight step.
    step = .04 if hypot(*velocity) > 2400 else .08
    _VECTORS.pack_into(inputs, 0, *ball, *velocity, step)
    offset = _VECTORS.size
    for car in cars:
        _CAR.pack_into(inputs, offset, *car.pos, *car.vel, car.yaw, car.boost, car.grounded, car.pitch, car.roll)
        offset += _CAR.size
    if kernel(inputs, count, outputs) != count:
        return None
    return _HIT.iter_unpack(outputs)


if __name__ == "__main__":
    if not ensure_native():
        raise SystemExit("Native interception estimates unavailable. Python fallback remains active.")
    print("Native interception estimates ready.")
