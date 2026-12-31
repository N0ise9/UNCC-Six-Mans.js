"""Progress tests use the exact frozen driver and cannot block the learner."""
from concurrent.futures import Future
from io import BytesIO
import json
import os
import subprocess
import sys
from unittest import TestCase
from unittest.mock import patch

import torch

from academy_workers import MemoryPressure
import league_progress_drills as progress


class DrivingProgress(TestCase):
    def setUp(self):
        self.work = progress.DrillWorker()
        self.addCleanup(self.work.close)
        self.capacity = self.enterContext(patch("academy_workers.league_capacity"))
        self.spawn = self.enterContext(patch.object(progress.subprocess, "Popen"))
        self.child = self.spawn.return_value
        self.child.returncode = 0
        self.child.poll.return_value = None
        self.executor = self.enterContext(patch.object(progress, "ThreadPoolExecutor"))
        self.send = self.executor.return_value.submit
        self.task = self.send.return_value = Future()
        self.packet = {"update": 38, "model": {"weight": torch.ones(2)}}

    def test_lazy_single_worker_owns_packet_until_polled(self):
        self.assertFalse(self.work.busy)
        self.assertIsNone(self.work.poll())
        self.executor.assert_not_called()
        self.work.submit(self.packet)
        self.capacity.assert_called_once_with(1)
        self.assertTrue(self.work.busy)
        self.assertIsNone(self.work.poll())
        self.packet["model"]["weight"].zero_()
        send, child, payload, update = self.send.call_args.args
        self.assertEqual(update, 38)
        saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        self.assertEqual(saved["model"]["weight"].tolist(), [1., 1.])
        args = self.spawn.call_args.kwargs
        self.assertEqual(args["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(args["env"]["OPENBLAS_NUM_THREADS"], "1")
        if os.name == "nt":
            self.assertTrue(args["creationflags"] & subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            self.assertTrue(args["creationflags"] & subprocess.CREATE_NO_WINDOW)
            if sys.prefix != sys.base_prefix:
                self.assertEqual(self.spawn.call_args.args[0][0], sys._base_executable)
                self.assertEqual(args["env"]["__PYVENV_LAUNCHER__"], sys.executable)
        scores = dict(defense=5, positioning=3, recovery=8, approaches=46)
        child.communicate.return_value = (json.dumps([update, scores]).encode(), b"")
        self.task.set_result(send(child, payload, update))
        with self.assertRaises(RuntimeError):
            self.work.submit(self.packet)
        self.assertEqual(self.work.poll(), (update, scores))
        self.assertIsNone(self.work.poll())
        self.assertFalse(self.work.busy)

    def test_failure_is_consumed_once_and_cannot_be_scored(self):
        self.work.submit(self.packet)
        self.child.returncode = 1
        self.child.communicate.return_value = (b"", b"bad packet")
        with self.assertRaisesRegex(RuntimeError, "bad packet"):
            progress._collect(self.child, b"payload", 38)
        self.task.set_exception(RuntimeError("worker failed"))
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            self.work.poll()
        self.assertIsNone(self.work.poll())
        self.send.return_value = Future()
        self.work.submit(self.packet)
        self.assertEqual(self.executor.call_count, 1)
        self.assertEqual(self.spawn.call_count, 2)

    def test_pressure_does_not_launch_a_worker(self):
        self.capacity.side_effect = MemoryPressure()
        with self.assertRaises(MemoryPressure):
            self.work.submit(self.packet)
        self.spawn.assert_not_called()
        self.assertFalse(self.work.busy)

    def test_close_stops_a_pending_child_and_drains_the_pipe(self):
        self.work.submit(self.packet)
        self.work.close()
        self.work.close()
        self.child.kill.assert_called_once()
        self.executor.return_value.shutdown.assert_called_once_with(wait=True)
        self.assertFalse(self.work.busy)
        self.assertIsNone(self.work.poll())

    def test_cannot_file_metrics_under_another_update(self):
        self.child.communicate.return_value = (b'[7, {}]', b'')
        with self.assertRaises(ValueError):
            progress._collect(self.child, b"payload", 38)

    def test_timeout_joins_child_before_releasing_worker(self):
        self.child.communicate.side_effect = [subprocess.TimeoutExpired("drills", 240), (b"", b"")]
        with self.assertRaises(subprocess.TimeoutExpired):
            progress._collect(self.child, b"payload", 38)
        self.child.kill.assert_called_once()
        self.child.communicate.assert_called_with()
