"""Check what a student actually sees and what earns credit in ordinary play."""
from collections import Counter
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Car, Controls, Frame
from neural_choices import Choices
import neural_curriculum
from neural_features import INPUTS, V4_WIDTH, V5_WIDTH, WIDTH
from neural_play import Arena, threat
from neural_transfer import Moves, plan, recover, reinforce_entry, report
from neural_trials import SKILLS


TEACHER = dict(live={}, prior={}, replays={}, timing={})


def settings(mute):
    rates = dict.fromkeys(plan(Counter()), float(mute))
    return dict(dict.fromkeys(SKILLS, .3), transfer=rates, curriculum=neural_curriculum.plan(Counter()))


def tags(field):
    return [np.count_nonzero(row[o+V4_WIDTH:o+V5_WIDTH])
            for row in field.observations() for o in (0, WIDTH)]


class TransferTests(TestCase):
    def test_team_roles_and_both_observations_fade_together(self):
        for muted in (True, False):
            field = Arena(3, Random(33), "situations")
            with patch.object(field.rng, "random", return_value=.75):
                field.reset(TEACHER, [], [], settings(muted))
            self.assertIsNotNone(field.joint)
            for _ in range(2):
                self.assertEqual(tags(field), [0 if muted else 2]*6)
                field.act_team([Controls()]*3)
            field.length = field.ticks+1
            field.act_team([Controls()]*3)
            self.assertEqual(field.stats["transfer_3_independent"], int(muted))
            self.assertEqual(field.stats["transfer_3_guided"], int(not muted))

    def test_retry_repeats_the_varied_start_without_a_cue_or_an_extra_fresh_score(self):
        field = Arena(2, Random(153), "mechanics")
        field.cycle.fresh = 1
        with patch.object(field.schedule, "next", return_value="air_dribble"):
            field.reset(TEACHER, [], [], settings(False))
        before = neural_curriculum.physical_start(field.frame)
        self.assertEqual(tags(field), [2, 2])
        field.length = 1
        field.act(Controls())
        field.reset(TEACHER, [], [], settings(False))
        self.assertTrue(field.cycle.retry)
        self.assertEqual(tags(field), [0, 0])
        self.assertEqual(neural_curriculum.physical_start(field.frame), before)
        field.length = 1
        field.act(Controls())
        self.assertEqual(field.stats["transfer_2_guided"], 1)
        self.assertEqual(field.stats["transfer_2_independent"], 0)

    def test_openings_have_neither_an_objective_nor_a_required_move(self):
        for size in (1, 2, 3):
            field = Arena(size, Random(77+size), "situations")
            for _ in range(15):
                with patch.object(field.rng, "random", return_value=.44):
                    field.reset(TEACHER, [], [], settings(False))
                self.assertIsNotNone(field.opening)
                self.assertIsNone(field.uncued)
                self.assertEqual(tags(field), [0]*size*2)
                self.assertFalse(field.exercise or field.skill or field.joint or field.drill)
                field.length = 1
                _, done, _ = field.act_team([Controls()]*size)
                self.assertTrue(done)
            self.assertEqual(field.stats[f"transfer_{size}_situations"], 15)
            self.assertEqual(field.stats[f"transfer_{size}_beneficial"], 0)

    def test_only_confirmed_entry_and_follow_through_can_earn_credit(self):
        for mode in ("wall", "air"):
            for result in ("good", "miss", "intercepted", "no launch", "ordinary drill"):
                car = Car(0, 0, (0, 300, 17), (0, 800, 0), 1.57, 70)
                start = Frame(0, car, (), (0, 600, 380), (0, 0, 0))
                moves = Moves(1, result != "ordinary drill")
                stats, reward = Counter(), [0.]
                player = replace(car, pos=(4070 if mode=="wall" else 0, 450, 350),
                                 grounded=mode=="wall")
                high = replace(start, me=player)
                prior = high if result=="no launch" else start
                for tick in range(1, 22):
                    after = replace(high, touched=tick==3 and result!="miss",
                                    velocity=(0, 1100, 0) if tick>=3 else start.velocity,
                                    ball=(0, 600 + max(0, tick-3)*64, 385))
                    moves.step(tick, [prior], [after], [Controls(jump=tick==1)], ["first"],
                               result=="intercepted" and tick==10, 0, reward, stats, threat)
                    prior = after
                self.assertEqual(reward[0], .09 if result in ("good","ordinary drill") else 0.)
                row = report(stats)[0]
                self.assertEqual(row[mode+"Starts"], int(result not in ("ordinary drill","no launch")))
                self.assertEqual(row[mode+"Touches"], int(result in ("good", "intercepted")))

    def test_a_teammate_cannot_finish_someone_elses_air_entry(self):
        start = Frame(0, Car(0, 0, (0, 0, 17), (0, 900, 0), 1.57, 70), (), (0, 200, 345), (0, 0, 0))
        mate = replace(start, me=replace(start.me, id=2))
        high = replace(start, me=replace(start.me, grounded=False, pos=(0, 160, 300)),
                       velocity=(0, 900, 0), touched=True)
        moves, stats, reward = Moves(2, True), Counter(), [0., 0.]
        moves.step(1, [start, mate], [high, mate], [Controls(jump=True), Controls()],
                   ["first", "last"], False, 0, reward, stats, threat)
        self.assertIsNotNone(moves.pending)
        moves.step(2, [high, mate], [replace(high, touched=False), replace(mate, touched=True)],
                   [Controls(), Controls()], ["last", "first"], False, 1, reward, stats, threat)
        self.assertIsNone(moves.pending)
        self.assertIsNone(moves.confirmed)
        self.assertFalse(moves.useful)
        self.assertEqual(reward, [0., 0.])

    def test_changed_inputs_and_entry_credit_never_cross_a_reset_or_replace_a_rollout(self):
        rows = [(np.zeros((1, INPUTS)), np.ones((1,8), int), [False], [[-1]*8]) for _ in range(5)]
        rows[1][-2][0] = True
        current = (np.zeros(INPUTS), np.ones(8, int), [-1]*8)
        changed = recover(rows, 0, [Controls()]*7, 6, current)
        self.assertEqual(changed, 4)
        self.assertEqual(current[-1], [-1]*5+[1]*3)
        reinforce_entry(rows, 0, 5, 1)
        self.assertEqual(rows[0][-1][0], [-1]*8)
        reinforce_entry(rows, 0, 3, 2)
        self.assertEqual(rows[2][-1][0][2:5], [1]*3)
        self.assertEqual(rows[4][-1][0][2:5], [-1]*3)
        for row in rows:
            self.assertTrue((row[1] == 1).all())
            self.assertFalse(row[0].any())

    def test_counterfactual_examples_cover_both_routes_only_in_reserved_slots(self):
        choices, stats, rng = Choices(), Counter(), Random(2381)
        for _ in range(44):
            choices.compare(rng, stats)
        self.assertEqual(sum(r["compared"] for r in report(stats)), 88)
        for route in ("low", "wall", "aerial"):
            self.assertGreater(sum(stats[f"entry_{i}_{route}"] for i in (1, 2, 3)), 4)
        x = np.zeros((440, INPUTS), np.float32)
        y = np.full((440, 8), -1, np.int64)
        choices.mix((x,y), rng)
        mask = np.isin(np.arange(len(x)) % 11, (2,5))
        self.assertTrue((y[mask] >= 0).all())
        self.assertTrue((y[~mask] == -1).all())
        self.assertTrue((y[mask,5] == 1).any())
        for offset in (0, WIDTH):
            self.assertFalse(x[:,offset+V4_WIDTH:offset+V5_WIDTH].any())
