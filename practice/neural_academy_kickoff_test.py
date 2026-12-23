"""Exercise the Academy taker against the normal field and opposing controller."""
from unittest import TestCase

import numpy as np

from academy_episode import _start, episode
from academy_feedback import measures
from academy_kickoff import kickoff_action
from academy_suite import curriculum
from neural_kickoff import kickoff_role


class KickoffInstructorTests(TestCase):
    def test_every_legal_taker_lane_wins_a_live_challenge_at_final_precision(self):
        # Independent fixtures with an immediate rival taker. The center
        # spawn can only be closest in singles, the right offset in 1s/2s.
        layouts = ((1, (7, 10, 17, 19, 22), {2048, 256, -256, 0, -2048}),
                   (2, (7, 10, 19, 46), {2048, 256, -2048, -256}),
                   (3, (7, 19, 46), {2048, -2048, 256}))
        for size, seeds, expected in layouts:
            spawns = set()
            for seed in seeds:
                with self.subTest(size=size, seed=seed):
                    args = ("kickoff", size, seed, 1.)
                    sim, _, _ = _start(*args)
                    spawns.add(round(sim.frame(0).me.pos[0]))
                    self.assertEqual(kickoff_role(sim.frame(0)), 0)
                    demo = episode(*args)
                    score, _ = measures(curriculum("kickoff"), dict(level=7, practiceRadius=2.), [demo])
                    self.assertEqual(score["passed"], 1)
                    self.assertLessEqual(demo["error"], 2.)
            self.assertEqual(spawns, expected)

    def test_second_takeoff_matters_after_the_diagonal_dodge_lands(self):
        for seed in (7, 10, 17, 22):
            with self.subTest(seed=seed):
                args = ("kickoff", 1, seed, 1.)
                demo = episode(*args)
                actions = demo["actions"].copy()
                launch, dodge, challenge = np.flatnonzero(np.diff(actions[:, 5], prepend=0) > 0)
                self.assertGreater(dodge - launch, 1)
                self.assertLess(actions[dodge, 2], .5)
                self.assertGreater(abs(actions[dodge, 3] - 1), .5)
                self.assertGreater(actions[dodge + 1, 2], 1.5)
                self.assertEqual(demo["states"][challenge, 35], 1)
                # Replay exactly the same speed flip but stay on the ground at impact.
                actions[challenge:, 5] = 0
                replay = iter(actions)
                miss = episode(*args, lambda _: next(replay, actions[-1])[None, :])
                self.assertTrue(demo["success"])
                self.assertFalse(miss["success"])

    def test_tied_teammate_does_not_copy_the_taker(self):
        sim, _, _ = _start("kickoff", 2, 10, 1.)
        for team in (0, 1):
            taker, trailer = sim.frame(team), sim.frame(team + 2)
            self.assertEqual(taker.me.pos[0], -trailer.me.pos[0])
            self.assertTrue(kickoff_action(taker, taker, 7).jump)
            follow = kickoff_action(trailer, trailer, 7)
            self.assertFalse(follow.boost or follow.jump)
