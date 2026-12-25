"""A coordinated pass must still be played after the runner's first touch."""
from math import cos, sin
from unittest import TestCase

import numpy as np

from academy_audit import starts
from academy_episode import _start, episode


class JointInstructionTests(TestCase):
    def test_live_forward_and_checking_runs_need_active_follow_through(self):
        seen = set()
        completed = 0
        for _, args in starts("joint_pass", 7, 202612251, 36):
            sim, _, passing = _start(*args)
            slot = passing.drill.outlet
            frame = sim.frame(slot)
            x, y = frame.me.pos[0]-frame.ball[0], frame.me.pos[1]-frame.ball[1]
            checking = cos(frame.me.yaw)*x + sin(frame.me.yaw)*y < 0.
            row = episode(*args)
            if not row["success"] or "joint" not in row or row["error"] > 2.:
                continue
            completed += 1
            mode = (args[1], checking)
            if mode in seen:
                continue
            seen.add(mode)
            size, receiver = args[1], slot//2
            states = row["states"].reshape(-1, size, row["states"].shape[1])
            controls = row["actions"].reshape(-1, size, 8)
            caught = np.flatnonzero(states[:, receiver, 8])[0]
            self.assertGreaterEqual(len(controls)-caught, 8)
            # Keep the release and the runner's actual approach intact, then
            # take the foot off the pedal from the first frame after contact.
            idle = np.tile([1., 1., 1., 1., 1., 0., 0., 0.], (size, 1))
            sequence = iter(enumerate(controls))

            def coast(_):
                tick, cmd = next(sequence, (len(controls), idle))
                cmd = cmd.copy()
                if tick >= caught:
                    cmd[receiver] = idle[receiver]
                return cmd

            self.assertFalse(episode(*args, coast)["success"])
        self.assertEqual(seen, {(size, checking) for size in (2, 3) for checking in (False, True)})
        self.assertGreaterEqual(completed, 31)
