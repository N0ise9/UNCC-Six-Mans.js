"""Test learned route corrections separately from the policy's timing decisions."""
from itertools import chain, repeat
from unittest import TestCase

import numpy as np
import torch

from academy_audit import starts
from academy_episode import episode
from academy_feedback import measures
from academy_mechanics import _upgrade
from academy_routes import Routes
from academy_suite import curriculum
from neural_features import OBJECTIVES


FINAL = dict(level=7, practiceRadius=2.)


class TacticalRoutesTests(TestCase):
    def test_contested_joint_pass_allows_release_but_still_requires_receiver_control(self):
        # These three challenges previously intercepted the sender before
        # every release. One clean reception leads to sustained possession.
        trials = list(starts("joint_pass", 7, 2026122425, 18))
        for i in (1, 12, 16):
            args = trials[i][1]
            row = episode(*args)
            self.assertGreaterEqual(row["progress"], .25)
            self.assertLess(row["error"], 2.)
            inputs = row["actions"].reshape(-1, args[1], 8)
            idle = np.tile([1., 1., 1., 1., 1., 0., 0., 0.], (args[1], 1))
            # A delay of four decisions still loses the race to the defender.
            late = chain(repeat(idle, 4), inputs)
            self.assertEqual(episode(*args, lambda _: next(late, idle))["progress"], 0.)
            if i == 16:
                self.assertTrue(row["success"])
                actions = iter(inputs)
                def passive_receiver(x):
                    cmd = next(actions, idle).copy()
                    cmd[x[:, OBJECTIVES["receive_pass"][1]] > 0] = idle[0]
                    return cmd
                self.assertFalse(episode(*args, passive_receiver)["success"])

    def test_legacy_calibration_is_preserved_without_enabling_new_routes(self):
        module = torch.nn.Module()
        module.routes = Routes()
        old = module.state_dict()
        for name in ("routes.examples", "routes.gains", "routes.moments"):
            old[name] = torch.full_like(old[name][:2], 15)
        module.load_state_dict(old)
        # Advancement compares the stored certificate directly, without
        # passing it through load_state_dict. Both views must match.
        certificate = _upgrade(dict(old))
        for key, value in module.state_dict().items():
            self.assertTrue(torch.equal(value, certificate[key]), key)
        for name, saved in old.items():
            if saved.ndim:
                loaded = module.state_dict()[name]
                self.assertTrue(torch.equal(loaded[:2], saved))
                self.assertFalse(loaded[2:].any())
        old["routes.examples"] = old["routes.examples"][:1]
        with self.assertRaises(RuntimeError):
            module.load_state_dict(old)

    def test_verified_turns_generalize_without_controlling_the_jump_or_boost(self):
        for key in ("avoid_demo", "boost_steal"):
            skill, routes = curriculum(key), Routes()
            lessons = [episode(key, 1, seed, .93) for seed in range(4)]
            routes.fit(key, [dict(r, success=False) for r in lessons], skill, FINAL)
            self.assertFalse(routes.examples.any())
            routes.fit(key, lessons*8, skill, FINAL)
            for size in (1, 2, 3):
                case = (key, size, 761+size, .9)
                # Hold all other controls fixed while replaying a different
                # approach. Remove the instructor's yaw and steering.
                controls = iter(episode(*case)["actions"])
                def calibrate(x):
                    command = next(controls, np.array([2., 1., 1., 1., 1., 0., 0., 0.]))[None].copy()
                    command[:, [1, 3]] = 1.
                    prior = command.copy()
                    routes.steer(x, command)
                    if key == "avoid_demo" and x[0, 77] < 0:
                        np.testing.assert_array_equal(command, prior)
                    np.testing.assert_array_equal(command[:, 5:], prior[:, 5:])
                    return command
                result = episode(*case, calibrate)
                with self.subTest(key=key, size=size):
                    self.assertEqual(measures(skill, FINAL, [result])[0]["passed"], 1)
