"""Kickoff practice never changes qualification or live controller outputs."""
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Car, Frame
from neural_examples import Examples
from neural_kickoff import kickoff_role, kickoff_target
from neural_play import ScriptedTeam
from neural_trials import _play, reset_skill, skill_success
from simulation import Simulation


TEACHER = {"live": {}, "prior": {}, "replays": {}, "timing": {}}


def opening(team):
    d = 1 - 2*team
    cars = [Car(i, team, (d*x, d*y, 17), (0., 0., 0.), 0., 33.)
            for i, (x, y) in enumerate(((2048, -2560), (-2048, -2560), (0, -4608)))]
    return [Frame(0, me, tuple(c for c in cars if me != c), (0, 0, 93), (0, 0, 0), kickoff=True)
            for me in cars]


class KickoffTests(TestCase):
    def test_mirrored_ties_keep_one_taker_even_if_trailer_passes(self):
        for team in (0, 1):
            frames = opening(team)
            self.assertEqual(list(map(kickoff_role, frames)), [0, 1, 2])
            for role, start in enumerate(frames):
                now = replace(start, me=replace(start.me, pos=(0, 0, 17)))
                controls = kickoff_target(now, start, 12/15)
                self.assertEqual(controls.jump, role == 0)
                self.assertEqual(controls.boost, role == 0)

    def test_boost_flip_and_release_do_not_continue_after_contact(self):
        start = opening(1)[0]
        actions = [kickoff_target(start, start, i/15) for i in range(26)]
        self.assertEqual([a.jump for a in actions[12:15]], [True, False, True])
        self.assertEqual(actions[14].pitch, -1.)
        self.assertFalse(actions[19].boost)
        self.assertTrue(actions[23].boost)
        self.assertIsNone(kickoff_target(replace(start, kickoff=False), start, .8))
        self.assertIsNone(kickoff_target(start, replace(start, kickoff=False), .8))
        self.assertIsNone(kickoff_target(start, start, 3.))
        self.assertIsNone(kickoff_target(opening(0)[0], start, .8))
        self.assertIsNone(kickoff_target(replace(start, me=replace(start.me, demolished=True)), start, .8))

    def test_fresh_starts_cover_each_spawn_and_mode_against_a_challenger(self):
        rng = Random(3922)
        spawns = set()
        for size in (1, 2, 3):
            sim = Simulation(rng.getrandbits(63), size)
            wins = 0
            for i in range(18):
                slot = i % (size*2)
                reset_skill(sim, size, slot, "kickoff", rng, .5)
                origins = [sim.frame(s) for s in range(slot % 2, size*2, 2)]
                start = origins[slot//2]
                spawns.add(abs(round(start.me.pos[0])))
                self.assertEqual(kickoff_role(start), 0)

                def play(frames, reset):
                    return [kickoff_target(f, origin, f.time)
                            for f, origin in zip(frames, origins, strict=True)]

                rival = ScriptedTeam("aggressive")
                teams = (rival, play) if slot % 2 else (play, rival)
                for _, _, hits in _play(sim, size, teams, None, 180):
                    if any(hits):
                        wins += skill_success("kickoff", start, sim.frame(slot), hits[slot])
                        break
            self.assertGreaterEqual(wins, 16)
        self.assertEqual(spawns, {0, 256, 2048})

    def test_reject_a_kickoff_turned_back_in_the_follow_up(self):
        demos = Examples(47)
        observed = []

        def returned(sim, *args, **kwargs):
            touched = False
            original = sim.frame
            for row in _play(sim, *args, **kwargs):
                if touched:
                    def away(i):
                        frame = original(i)
                        return replace(frame, ball=(0., -500. * frame.me.direction, 93.))
                    observed.append(True)
                    with patch.object(sim, "frame", side_effect=away):
                        yield row
                else:
                    touched = any(row[-1])
                    yield row

        with patch.object(demos.rng, "choices", return_value=["kickoff"]), \
                patch("neural_examples._play", returned):
            self.assertIsNone(demos.attempt(TEACHER))
        self.assertEqual(len(observed), 6)
        self.assertEqual(demos.count, 0)

    def test_only_verified_sequences_are_sampled_with_release_timing(self):
        demos = Examples(921)
        with patch.object(demos.rng, "choices", return_value=["kickoff"]):
            with patch("neural_examples.skill_success", return_value=False):
                self.assertIsNone(demos.attempt(TEACHER))
                self.assertEqual(demos.count, 0)
            for _ in range(12):
                demos.attempt(TEACHER)
        self.assertGreaterEqual(demos.kickoff.sum(), 40)
        self.assertTrue(np.all(demos.x[:demos.count, 3] == 1))
        self.assertTrue(np.all(demos.y[:demos.count, 0] == 2))
        demos.x[:, 0] = demos.kickoff
        x, y = demos.sample(256)
        self.assertTrue(np.all(x[3::11, 0] == 1))
        self.assertGreater(np.count_nonzero(y[:, 5]), 0)
