"""Check kickoff demonstrations separately from team assignments in live play."""
from dataclasses import replace
from math import hypot
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Car, Controls, Frame
from neural_examples import Examples
from neural_kickoff import TeamKickoff, kickoff_role, kickoff_target
from neural_play import Arena, ScriptedTeam, rotation
from neural_trials import SKILLS, _play, reset_skill, skill_success
from simulation import Simulation


TEACHER = {"live": {}, "prior": {}, "replays": {}, "timing": {}}


def opening(team):
    d = 1 - 2*team
    cars = [Car(i, team, (d*x, d*y, 17), (0., 0., 0.), 0., 33.)
            for i, (x, y) in enumerate(((2048, -2560), (-2048, -2560), (0, -4608)))]
    return [Frame(0, me, tuple(c for c in cars if me != c), (0, 0, 93), (0, 0, 0), kickoff=True)
            for me in cars]


class KickoffTests(TestCase):
    def test_training_labels_keep_spawn_order_without_driving_the_learner(self):
        for team in (0, 1):
            left, right, back = opening(team)
            self.assertEqual(rotation([back, right, left]), ["last", "second", "first"])
            arena = Arena(3, Random(52), lane="matches")
            arena.reset(TEACHER, [], [], dict.fromkeys(SKILLS, .1))
            arena.team = arena.slot = team
            arena.new_play()
            original = [seat.role for seat in arena.learners]
            taker = original.index("first")
            self.assertEqual(kickoff_role(arena.learners[taker].frame), 0)
            # Withhold the taker and let support drive forward. The instructor
            # still labels the original taker, without replacing sampled inputs.
            actions = [Controls() if i == taker else Controls(throttle=1., boost=True)
                       for i in range(3)]
            with patch.object(arena.sim, "step_neural", wraps=arena.sim.step_neural) as step:
                for _ in range(15):
                    _, _, labels = arena.act_team(actions)
                    self.assertEqual([seat.role for seat in arena.learners], original)
                    self.assertEqual(step.call_args.args[team::2], tuple(actions))
                    self.assertEqual([i for i, row in enumerate(labels) if row[6] == 1], [taker])

    def test_live_team_has_one_taker_for_every_standard_spawn_combination(self):
        # Ranked by distance to center, then left before right in each pair.
        # In particular, the right diagonal beats the left offset.
        priority = (2048, -2048, 256, -256, 0)
        for size in (2, 3):
            for team in (0, 1):
                sim = Simulation(432, size)
                slots = range(team, 2*size, 2)
                seats = {i: TeamKickoff() for i in slots}
                for proposed in (Controls(), Controls(throttle=1., boost=True)):
                    layouts = set()
                    for _ in range(96):
                        sim.fresh_cars()
                        sim.reset("kickoff")
                        spawn = {i: round(sim.frame(i).me.pos[0] * (1-2*team)) for i in slots}
                        layout = tuple(sorted(spawn.values()))
                        if layout in layouts:
                            continue
                        layouts.add(layout)
                        taker = min(slots, key=lambda i: priority.index(spawn[i]))
                        with self.subTest(size=size, team=team, layout=layout, proposed=proposed):
                            # Leave rivals idle so each color must reach the ball itself.
                            controls = [Controls()] * (2*size)
                            for _ in range(45):
                                for i in slots:
                                    controls[i] = seats[i].apply(sim.frame(i), proposed)
                                sim.step_neural(*controls)
                                for i in slots:
                                    if i != taker:
                                        self.assertGreater(hypot(*sim.frame(i).me.pos[:2]), 900)
                                if not sim.frame(team).kickoff:
                                    break
                            self.assertEqual([i for i in slots if sim.frame(i).touched], [taker])
                            # Return control to the network and reuse seats next kickoff.
                            normal = Controls(throttle=-1., steer=-1.)
                            for i in slots:
                                self.assertEqual(seats[i].apply(sim.frame(i), normal), normal)
                    self.assertEqual(len(layouts), 10)

    def test_live_role_does_not_switch_when_the_support_car_moves_ahead(self):
        for team in (0, 1):
            left, right, _ = opening(team)
            taker, support = TeamKickoff(), TeamKickoff()
            charge = Controls(throttle=1., boost=True, jump=True)
            taker.apply(left, Controls())
            support.apply(right, charge)
            ahead = replace(right.me, pos=(0., -1800. * right.me.direction, 17.))
            left = replace(left, time=.6, others=(ahead, left.others[1]))
            right = replace(right, time=.6, me=ahead)
            self.assertTrue(taker.apply(left, Controls()).boost)
            waiting = support.apply(right, charge)
            self.assertFalse(waiting.boost or waiting.jump)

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

        from neural_trials import CoreAttempt
        step = CoreAttempt.step

        def returned(trial, frame, *args):
            if trial.contact is not None:
                observed.append(True)
                frame = replace(frame, ball=(0., -500. * frame.me.direction, 93.))
            return step(trial, frame, *args)

        with patch.object(demos.rng, "choices", return_value=["kickoff"]), \
                patch.object(CoreAttempt, "step", returned):
            self.assertIsNone(demos.attempt(TEACHER))
        self.assertEqual(len(observed), 6)
        self.assertEqual(demos.count, 0)

    def test_only_verified_sequences_are_sampled_with_release_timing(self):
        demos = Examples(921)
        with patch.object(demos.rng, "choices", return_value=["kickoff"]):
            with patch("neural_trials.skill_success", return_value=False):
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
