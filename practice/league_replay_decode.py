"""Bounded, reusable anonymous replay readers, one per executor thread."""
import os
from pathlib import Path
import struct
import subprocess
import threading

import numpy as np


_MAX_INPUT = 32*1024*1024
_MAX_OUTPUT = 100_000*(16+6*21)*4
_LENGTH = struct.Struct("<I")


def _matrix(data):
    if not 64 <= len(data) <= _MAX_OUTPUT or len(data) % 4:
        raise ValueError("Invalid frame count")
    flat = np.frombuffer(data, dtype="<f4")
    if flat[1] not in (1., 2., 3.):
        raise ValueError("Invalid seat count")
    frames = flat.reshape(-1, 16+42*int(flat[1]))
    if (len(frames) < 2 or len(frames) > 100_000 or not (np.diff(frames[:, 0]) > 0).all()
            or not (np.diff(frames[:, 2]) >= 0).all()):
        return None
    return frames if frames.flags.writeable else frames.copy()


if os.name == "nt":
    import ctypes as ct
    from ctypes import wintypes as wt

    class _Limits(ct.Structure):
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION. Only LimitFlags is set.
        _fields_ = [("times", ct.c_int64*2), ("flags", wt.DWORD),
                    ("working_set", ct.c_size_t*2), ("processes", wt.DWORD),
                    ("affinity", ct.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD),
                    ("io", ct.c_uint64*6), ("memory", ct.c_size_t*4)]

    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateJobObjectW.argtypes = (wt.LPVOID, wt.LPCWSTR)
    _kernel.CreateJobObjectW.restype = wt.HANDLE
    _kernel.SetInformationJobObject.argtypes = (wt.HANDLE, wt.DWORD, wt.LPVOID, wt.DWORD)
    _kernel.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
    _kernel.CloseHandle.argtypes = (wt.HANDLE,)

    def _job():
        # Parent death must also stop a wedged parser. The job handle is
        # non-inheritable, so only this process keeps the job alive.
        job = _kernel.CreateJobObjectW(None, None)
        if not job:
            raise ct.WinError(ct.get_last_error())
        limits = _Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _kernel.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits)):
            error = ct.get_last_error()
            _kernel.CloseHandle(job)
            raise ct.WinError(error)
        return job


def _close(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    proc.stdin.close()
    proc.stdout.close()


class DecoderPool:
    """Enter before the executor so all outstanding requests drain before close."""

    def __init__(self, reader, workers=16, timeout=45):
        if not 1 <= workers <= 32 or not 0 < timeout <= 300:
            raise ValueError("Invalid decoder pool limits")
        self.reader = str(Path(reader))
        self.workers = workers
        self.timeout = timeout
        self._local = threading.local()
        self._lock = threading.Lock()
        self._children = set()
        self._active = False

    def __enter__(self):
        if self._active:
            raise RuntimeError("Reader pool already open")
        self._job = _job() if os.name == "nt" else None
        self._active = True
        return self

    def __exit__(self, *exc):
        self._active = False
        if self._job:
            _kernel.CloseHandle(self._job)
        for child in self._children:
            _close(child)
        self._children.clear()
        self._local = threading.local()

    def _spawn(self, streaming):
        with self._lock:
            if len(self._children) >= self.workers:
                raise RuntimeError("Decoder pool smaller than calling executor")
            args = [self.reader, "--stream"] if streaming else [self.reader]
            child = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if self._job and not _kernel.AssignProcessToJobObject(self._job, int(child._handle)):
                error = ct.get_last_error()
                _close(child)
                raise ct.WinError(error)
            self._children.add(child)
            return child

    def _retire(self, child):
        _close(child)
        with self._lock:
            self._children.remove(child)
        self._local.child = None

    def decode(self, raw):
        if not self._active:
            raise RuntimeError("Reader pool is closed")
        if not raw or len(raw) > _MAX_INPUT:
            return None
        proc = getattr(self._local, "child", None)
        if proc is None:
            self._local.child = proc = self._spawn(True)
        try:
            # Cover writes as well as reads. Join before reusing this pipe so
            # an expired request cannot kill its successor.
            timer = threading.Timer(self.timeout, proc.kill)
            timer.start()
            try:
                proc.stdin.write(_LENGTH.pack(len(raw)))
                proc.stdin.write(raw)
                proc.stdin.flush()
                length, = _LENGTH.unpack(proc.stdout.read(4))
                if not length:
                    return None
                if length > _MAX_OUTPUT:
                    raise ValueError("Invalid reply length")
                data = bytearray(length)
                if proc.stdout.readinto(data) != length:
                    raise EOFError
                return _matrix(data)
            finally:
                timer.cancel()
                timer.join()
        except (EOFError, OSError, struct.error, ValueError):
            self._retire(proc)
        # Crash, timeout or broken framing. Retry only this replay with the
        # original one-shot protocol, then spawn a fresh stream on next use.
        proc = self._spawn(False)
        try:
            data, _ = proc.communicate(raw, timeout=self.timeout)
            return None if proc.returncode else _matrix(data)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
        finally:
            self._retire(proc)
