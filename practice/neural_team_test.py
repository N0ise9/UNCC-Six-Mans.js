"""One physics result per field, independent histories and returns for allied cars."""
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from arena import Car, Controls, Frame
from neural_features import V3_WIDTH, WIDTH, observe
from neural_model import Agent, log_probs
from neural_passing import Release
from neural_play import Arena, guidance, rotation, support_quality
from neural_rollouts import Fields, curriculum, partition
from neural_trials import SKILLS


TEACHER = {"live": {}, "prior": {}, "replays": {}, "timing": {}}
LEVELS = dict.fromkeys(SKILLS, .1)


def field(size=3, lane="situations", team=0):
    arena = Arena(size, Random(101), lane)
    arena.reset(TEACHER, [], [], LEVELS)
    arena.team = arena.slot = team
    if lane == "situations":
        arena.sim.reset("midfield")
    arena.new_play()
    return arena


class TeamArenaTests(TestCase):
    def test_controls_and_two_tick_history_stay_with_each_car_on_either_team(self):
        for team in (0, 1):
            arena = field(team=team)
            seats = range(team, 6, 2)
            self.assertEqual(arena.learner_count, 3)
            commands = [Controls(throttle=float(i - 1)) for i in range(3)]
            expected = np.stack([observe(arena.read(i)) for i in seats])
            np.testing.assert_array_equal(arena.observations(), np.tile(expected, (1, 2)))
            with patch.object(arena.sim, "step_neural", wraps=arena.sim.step_neural) as step:
                for _ in range(2):
                    rewards, terminal, teachers = arena.act_team(commands)
                    self.assertFalse(terminal)
                    self.assertEqual(len(rewards), 3)
                    self.assertEqual(np.shape(teachers), (3, 8))
                    self.assertEqual(step.call_args.args[team::2], tuple(commands))
                self.assertEqual(step.call_count, 2)
            now = np.stack(arena.observations())
            np.testing.assert_array_equal(now[:, WIDTH:], expected)
            np.testing.assert_array_equal(now[:, :V3_WIDTH], [observe(arena.read(i))[:V3_WIDTH] for i in seats])
            np.testing.assert_array_equal(now[:, V3_WIDTH], [-1., 0., 1.])
            self.assertEqual(arena.stats["team_steps"], 6)
            with self.assertRaises(ValueError):
                arena.act_team(commands[:2])

    def test_drills_train_one_car_and_still_field_complete_teams(self):
        for lane in ("fundamentals", "mechanics", "mixed"):
            arena = field(lane=lane)
            self.assertEqual(arena.learner_count, 1)
            self.assertEqual(len(arena.ally_slots), 2)
            self.assertEqual(len(arena.act_team([Controls()])[0]), 1)
            self.assertEqual(arena.stats["team_steps"], 0)

    def test_shared_match_outcome_counted_once_per_seat_and_one_episode(self):
        for team in (0, 1):
            for scoring in (0, 1):
                arena = field(lane="matches", team=team)
                arena.ticks = arena.length - 1
                score = (int(not scoring), scoring)
                values = [seat.value for seat in arena.learners]
                ending = [replace(arena.sim.frame(i), scores=score) for i in range(6)]
                with patch.object(arena.sim, "step_neural", return_value=True), \
                        patch.object(arena.sim, "frame", side_effect=ending.__getitem__):
                    rewards, done, _ = arena.act_team([Controls()] * 3)
                self.assertTrue(done)
                np.testing.assert_allclose(np.add(rewards, values), 7 if team == scoring else -7)
                self.assertEqual(arena.stats["episodes"], 1)
                self.assertEqual(arena.scores, score)

    def test_kickoff_reset_clears_all_histories_and_pending_pass(self):
        arena = field(lane="matches")
        attack = arena.attack
        attack.owner = attack.last = 0
        attack.release = Release(0, arena.learners[1].frame.me, (0, 0), (0, 1600), False)
        ending = [replace(arena.sim.frame(i), scores=(1, 0)) for i in range(6)]
        with patch.object(arena.sim, "step_neural", return_value=True), \
                patch.object(arena.sim, "frame", side_effect=ending.__getitem__):
            _, done, _ = arena.act_team([Controls()] * 3)
        self.assertFalse(done)
        self.assertIsNot(attack, arena.attack)
        self.assertIsNone(arena.attack.release)
        self.assertTrue(arena.first)
        for row in arena.observations():
            np.testing.assert_array_equal(row[:WIDTH], row[WIDTH:])
        self.assertEqual(arena.scores, (1, 0))
        self.assertEqual(arena.stats["episodes"], 0)

    def test_kickoff_guidance_applies_even_during_jump(self):
        arena = field(lane="matches")
        arena.learners[1].frame = replace(arena.learners[1].frame,
                                          me=replace(arena.learners[1].frame.me, grounded=False))
        with patch("neural_play.kickoff_target", return_value=Controls(jump=True)) as kickoff:
            _, _, targets = arena.act_team([Controls()] * 3)
            self.assertEqual([row[5] for row in targets], [1, 1, 1])
            self.assertEqual(kickoff.call_count, 3)
            for seat, call in zip(arena.learners, kickoff.call_args_list, strict=True):
                self.assertEqual(call.args[1], seat.start)
                self.assertEqual(call.args[2], 0)

    def test_individual_shot_credit_not_duplicated(self):
        arena = field()
        ending = [replace(arena.sim.frame(i), touched=(i == 2)) for i in range(6)]
        values = [seat.value for seat in arena.learners]
        with patch.object(arena.sim, "step_neural", return_value=False), \
                patch.object(arena.sim, "frame", side_effect=ending.__getitem__), \
                patch("neural_play.support_quality", return_value=0.), \
                patch("neural_play.touch_quality", return_value=.22) as touch, \
                patch("neural_play.potential", return_value=0.):
            rewards, _, _ = arena.act_team([Controls()] * 3)
        self.assertEqual(touch.call_count, 1)
        np.testing.assert_allclose(np.add(rewards, values), [0., .22, 0.])

    def test_assist_requires_an_uninterrupted_connection(self):
        for interrupted in (True, False):
            arena = field(size=2)
            arena.ticks = 12
            attack = arena.attack
            attack.owner = 0
            attack.last = 3
            car = Car(2, 0, (1450, 580, 17), (0, 600, 0), 1.57, 50.)
            attack.release = Release(3, replace(car, pos=(1450, 360, 17), vel=(0, 0, 0)),
                                     (1450, 0), (0, 1600), False)
            attack.actions[1].extend([(1., 1., False, False)]*5)
            before = [Frame(0, me, (), (1450, 800, 93), (0, 1600, 0))
                      for me in (replace(car, id=0, pos=(1450, 0, 17)), car)]
            for seat, frame in zip(arena.learners, before):
                seat.frame = frame
                seat.value = 0.
            after = [replace(f, me=replace(f.me, pos=(1450, 780, 17)) if i else f.me,
                             ball=(1450, 900, 93), velocity=(0, 2000, 0), touched=bool(i))
                     for i, f in enumerate(before)]
            with patch.object(arena.sim, "frame", return_value=replace(before[0], touched=interrupted)), \
                    patch.object(arena.sim, "step_neural", return_value=False), \
                    patch.object(arena, "read", side_effect=lambda i: after[i//2]), \
                    patch.object(arena, "rivals", return_value=[Controls()]*2), \
                    patch.object(arena, "_targets", return_value=[]), \
                    patch("neural_play.potential", return_value=0.), \
                    patch("neural_play._Seat.control", return_value=0.), \
                    patch("neural_play.touch_quality", return_value=0.), \
                    patch("neural_play.support_quality", return_value=0.):
                rewards, _, _ = arena.act_team([Controls(1., steer=1.)]*2)
            self.assertEqual(rewards, [0., 0.] if interrupted else [.125, .25])
            self.assertAlmostEqual(arena.touch_budget, .65)

    def test_role_changes_and_ambiguous_actions(self):
        challenger = Car(2, 0, (0, -200, 17), (0, 0, 0), 1.57, 70)
        middle = replace(challenger, id=4, pos=(1100, -1400, 17))
        deep = replace(challenger, id=8, pos=(100, -4100, 17))
        frames = [Frame(0, player, (), (0, 0, 93), (0, 0, 0)) for player in (middle, challenger, deep)]
        self.assertEqual(rotation(frames), ["second", "first", "last"])
        frames[1] = replace(frames[1], me=replace(challenger, demolished=True))
        self.assertEqual(rotation(frames), ["first", None, "last"])
        self.assertIsNone(guidance(frames[0], "second", Controls(), "support"))
        urgent = replace(frames[2], velocity=(0, -2000, 0))
        self.assertIsNone(guidance(urgent, "last", Controls(throttle=1.), "challenge"))
        box = replace(frames[2], ball=(0, -3600, 93))
        self.assertGreater(support_quality(box, challenger, "last"), 0.)

    def test_team_policy_rows_and_teacher_controls_are_aligned(self):
        torch.set_num_threads(1)
        groups = partition(12, 4)
        plan = curriculum(groups)
        widths = []
        actor = Agent().eval()
        for sizes, lanes in zip(groups, plan, strict=True):
            fields = Fields(sizes, lanes)
            data, stats = fields.run(actor, 6, LEVELS, (TEACHER, []), {1: [], 2: [], 3: []}, lambda: None)
            width = sum(arena.learner_count for arena in fields.arenas)
            widths.append(width)
            self.assertEqual(len(data.states), width * 6)
            self.assertEqual(np.shape(data.teacher), (width * 6, 8))
            self.assertEqual(stats["team_steps"], 6 * sum(a.learner_count for a in fields.arenas
                                                         if a.learner_count > 1))
            with torch.inference_mode():
                logits, _, _ = actor(torch.from_numpy(data.states))
                old, _ = log_probs(logits, torch.from_numpy(data.actions))
            np.testing.assert_allclose(old.numpy(), data.old_logp, atol=1e-5)
        self.assertCountEqual(widths, [4, 4, 5, 5])
