"""Exercise the real pipe, watchdog, one-shot fallback and worker lifecycle."""
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from league_replay_decode import DecoderPool, _matrix


_CHILD = r"""
import struct, sys, time
read, write = sys.stdin.buffer, sys.stdout.buffer
def result(raw):
    if raw == b"hang":
        time.sleep(30)
    return (struct.pack("<3f", 1., 1., 1.) + bytes(55*4) +
            struct.pack("<3f", 2., 1., 1.) + bytes(55*4))
if "--stream" in sys.argv:
    while True:
        length = read.read(4)
        if not length:
            break
        raw = read.read(struct.unpack("<I", length)[0])
        if raw == b"crash":
            sys.exit(1)
        if raw == b"huge":
            write.write(bytes([255])*4)
            sys.exit(0)
        data = b"" if raw == b"bad" else result(raw)
        write.write(struct.pack("<I", len(data)) + data)
        write.flush()
else:
    write.write(result(read.read()))
"""


class DecoderPoolTests(TestCase):
    def setUp(self):
        self.procs = []
        popen = subprocess.Popen

        def spawn(cmd, **kwargs):
            p = popen([sys.executable, "-u", "-c", _CHILD, *cmd[1:]], **kwargs)
            self.procs.append(p)
            return p

        mock = patch("league_replay_decode.subprocess.Popen", side_effect=spawn)
        mock.start()
        self.addCleanup(mock.stop)

    def tearDown(self):
        for proc in self.procs:
            self.assertIsNotNone(proc.poll())
            self.assertTrue(proc.stdin.closed and proc.stdout.closed)

    def test_reuse_rejection_and_writable_results(self):
        with DecoderPool("reader", 1) as pool:
            self.assertIsNone(pool.decode(None))
            self.assertIsNone(pool.decode(b"bad"))
            first = pool.decode(b"one")
            self.assertEqual(first.shape, (2, 58))
            self.assertTrue(first.flags.c_contiguous)
            first[0, 0] = 7.
            self.assertEqual(pool.decode(b"two")[0, 0], 1.)
            self.assertEqual(len(self.procs), 1)
        with self.assertRaises(RuntimeError):
            pool.decode(b"closed")

    def test_failed_stream_retried_once_then_replaced(self):
        with DecoderPool("reader", 1) as pool:
            for i, problem in enumerate((b"crash", b"huge")):
                self.assertEqual(pool.decode(problem).shape, (2, 58))
                self.assertEqual(len(self.procs), 2*i+2)
            self.assertEqual(pool.decode(b"ok").shape, (2, 58))
            self.assertEqual(len(self.procs), 5)

    def test_hung_reader_and_retry_are_both_stopped(self):
        with DecoderPool("reader", 1, timeout=.5) as pool:
            started = time.monotonic()
            self.assertIsNone(pool.decode(b"hang"))
            self.assertLess(time.monotonic()-started, 10.)
            self.assertEqual(len(self.procs), 2)
            self.assertEqual(pool.decode(b"ok").shape, (2, 58))

    def test_executor_reuses_only_one_child_per_worker(self):
        barrier = threading.Barrier(2, timeout=10)

        def read(i):
            barrier.wait()
            return pool.decode(b"sample")

        with DecoderPool("reader", 2) as pool, ThreadPoolExecutor(2) as executor:
            self.assertTrue(all(m.shape == (2, 58) for m in executor.map(read, range(6))))
            self.assertEqual(len(self.procs), 2)

    def test_rejects_invalid_dimensions_and_time_order(self):
        with self.assertRaises(ValueError):
            _matrix(struct.pack("<2f", 0., 12.)+bytes(56))
        raw = np.zeros((2, 58), np.float32)
        raw[:, 1] = 1.
        self.assertIsNone(_matrix(raw.tobytes()))
        raw[1, 0] = np.nan
        self.assertIsNone(_matrix(raw.tobytes()))
