"""Long replay-start practice, attribution, timing and driver transfer."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import torch

from league_large_lessons import LargeStudent
from league_learning import Learning
from league_memory import SHAPE
from league_rewards import KEYS
from league_sequences import SequenceLessons, TICKS, winners
from league_world import World
from match_freedom import INPUTS
from tests.league.neural_league_retention_test import game


class FourRuns:
    def __init__(self, mode=2, actor=0):
        self.info = SimpleNamespace(mode=mode, actors=(actor,))
        self.probe = SimpleNamespace(prepared=(None, self.info), held_out=False)
        n = 4*2*mode
        x = torch.zeros(n, INPUTS)
        x[:, 10:12] = 1.
        a = torch.zeros(n, 8)
        a[:, 0] = 1.5
        a[:, 1] = torch.arange(n)/n
        self.end = x.clone()
        self.rows = []
        for i in range(TICKS):
            b = a.clone()
            b[:, 6] = float(i % 2)
            self.rows.append(SimpleNamespace(
                x=x.clone(), mid=x.clone(), past=torch.full((n, *SHAPE), float(i)),
                a=a.clone(), b=b, active=torch.ones(n, dtype=torch.bool),
                terminal=torch.zeros(n, dtype=torch.bool), refined=torch.ones(n, dtype=torch.bool)))
        self.scores = torch.zeros(TICKS, 4)
        self.credits = torch.zeros(TICKS, 4, mode*2, len(KEYS))
        self.touches = torch.zeros(TICKS, 4, mode*2, dtype=torch.bool)

    def pay(self, tick, field, name, value, seat=None):
        if seat is None:
            seat = self.info.actors[0]
        self.credits[tick, field, seat, KEYS.index(name)] = value

    def selected(self):
        return winners(self.info, self.rows, list(self.scores), list(self.credits),
                       end=self.end, touches=self.touches)

    def teach(self, queue):
        queue.collect(self.probe, self.rows, list(self.scores), list(self.credits),
                      dict(end=self.end, touches=self.touches))


class SequencesTest(TestCase):
    def test_late_attack_and_actual_control_history_only(self):
        r = FourRuns()
        r.pay(74, 2, "shot", .15)
        self.assertEqual(r.selected(), [(8, 81, False, False)])
        q = SequenceLessons()
        r.teach(q)
        x, h, actions, teach, timing, _ = q.banks["attack"][0]
        self.assertEqual(len(x), 120)
        self.assertEqual(h[:, 0, 0].tolist(), list(range(21, 81)))
        self.assertTrue((actions[:, 0] == 1.).all())
        self.assertTrue((actions[:, 1] == .5).all())
        self.assertEqual(actions[:4, 6].tolist(), [0., 1., 0., 0.])
        self.assertFalse(teach[1, 1])  # Isolated press with no sustained boost.
        self.assertTrue(timing[0, 1].isnan())
        self.assertTrue(timing[-1].isnan().all())
        self.assertEqual(q.report()["ticks"], 60)

    def test_orange_save_and_interception_must_stay_safe(self):
        r = FourRuns(mode=3, actor=5)
        r.scores[72, :2] = 1.
        r.pay(48, 3, "save", .3)
        self.assertEqual(r.selected(), [(23, 55, True, False)])
        r.end[23, 27] = 1.
        self.assertFalse(r.selected())
        r.end[23, 27] = 0.
        r.pay(48, 3, "save", 0.)
        r.pay(48, 3, "touch", .04)
        self.assertFalse(r.selected())
        r.rows[48].x[23, 1] = -.4
        r.touches[48, 3, 5] = True
        self.assertEqual(r.selected(), [(23, 55, True, False)])
        r.rows[49].x[23, 1] = -.4
        r.touches[49, 3, 4] = True
        self.assertFalse(r.selected())  # another car supplied the clearance
        r.touches[49, 3, 4] = False
        r.end[23, 19] = -.1
        self.assertFalse(r.selected())
        r.end[23, 19] = .1
        r.scores[95, 3] = 1.
        self.assertFalse(r.selected())

    def test_a_win_or_teammate_goal_does_not_teach_a_bystander(self):
        r = FourRuns()
        r.scores[34, 1] = 1.
        r.pay(34, 1, "team", 6.)
        r.pay(21, 1, "touch", .03)
        r.pay(27, 1, "shot", .15, seat=1)
        self.assertFalse(r.selected())
        r.pay(27, 1, "shot", 0., seat=1)
        r.pay(22, 1, "shot", .15)
        r.touches[20, 1, 0] = True
        r.touches[34, 1, 1] = True
        self.assertFalse(r.selected())  # teammate finish after a capped shot
        r.pay(34, 1, "assist", .32)
        self.assertEqual(r.selected(), [(4, 35, False, False)])
        r.rows[18].terminal[4] = True
        self.assertFalse(r.selected())

    def test_no_post_goal_demonstrations_or_unexecuted_last_midpoint(self):
        r = FourRuns(mode=1, actor=1)
        r.scores[23, 0] = -1.
        r.touches[23, 0, 1] = True
        r.pay(23, 0, "shot", .15)
        r.rows[23].refined[1] = False
        r.rows[23].terminal[1] = True
        r.scores[44, 0] = 1.
        r.pay(65, 0, "shot", .15)
        self.assertEqual(r.selected(), [(1, 24, False, True)])
        q = SequenceLessons()
        r.teach(q)
        self.assertEqual(len(q.banks["attack"][0][0]), 47)
        r.pay(23, 0, "shot", 0.)
        self.assertFalse(r.selected())

    def test_require_enough_evidence_and_advantage_over_matched_peers(self):
        r = FourRuns()
        for t in (1, 94):
            r.pay(t, 0, "shot", .15)
            self.assertFalse(r.selected())
            r.pay(t, 0, "shot", 0.)
        r.pay(20, 0, "chance", .075)
        r.pay(26, 0, "chance", .03, seat=3)
        self.assertFalse(r.selected())  # yielded an immediate counter
        r.pay(26, 0, "chance", 0., seat=3)
        r.pay(20, 1, "chance", .075)
        r.pay(20, 2, "chance", .075)
        self.assertFalse(r.selected())
        r.pay(20, 2, "chance", 0.)
        r.pay(21, 2, "demo", .09)
        self.assertFalse(r.selected())  # personal return beats only one
        r.pay(21, 2, "demo", 0.)
        self.assertEqual(len(r.selected()), 1)

    def test_sustained_forward_carry_and_training_only(self):
        r = FourRuns(mode=1)
        for tick in range(33, 40):
            r.pay(tick, 0, "pressure", .02/15)
        self.assertFalse(r.selected())
        r.pay(40, 0, "pressure", .02/15)
        self.assertEqual(r.selected(), [(0, 47, False, False)])
        r.pay(37, 0, "pressure", 0.)
        r.pay(49, 0, "pressure", .02/15)
        self.assertFalse(r.selected())  # separated bursts are not a carry
        q = SequenceLessons()
        for held in (True, None):
            r.probe.held_out = held
            with self.assertRaises(ValueError):
                r.teach(q)
        self.assertEqual(q.report()["groups"], 0)

    def test_real_driver_and_plan_update_without_changing_ppo_or_persisting_clips(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        student = LargeStudent("cpu")
        world = World("cpu")
        prior = world.state()
        del prior["sequences"]
        self.assertEqual(World("cpu", prior).report(), world.report())
        learning = Learning(root, root, "control")
        for i in range(1, 10):
            learning.retention.observe(game(i), 2, "ssl", i)
        baseline, alternate = deepcopy(student), deepcopy(learning)
        r = FourRuns()
        r.pay(48, 1, "shot", .15)
        r.teach(world.sequences)
        learning.rehearse(student, 9, 50_000_000, world=world)
        alternate.rehearse(baseline, 9, 50_000_000)
        for layer in ("actor", "plan"):
            current = getattr(student.model, layer).weight
            self.assertTrue(current.isfinite().all())
            self.assertFalse(torch.equal(current, getattr(baseline.model, layer).weight))
        self.assertFalse(student.ppo.state)
        self.assertFalse(student.validation.rows)
        self.assertEqual(world.report()["sequences"]["trainedTicks"], 55)
        restored = World("cpu", world.state())
        self.assertEqual(restored.report(), world.report())
        self.assertIsNone(restored.sequences.loss(student))
        for _ in range(2):
            self.assertEqual(world.sequences.loss(student)[1:], (1, 55))
        self.assertIsNone(world.sequences.loss(student))
