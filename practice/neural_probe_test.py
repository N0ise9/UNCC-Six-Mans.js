"""Isolated probe bookkeeping checks. No saved policies or replays required."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from arena import Car, Controls, Frame
from neural_probe import GroundProbe, starts, trials


class ProbeTests(unittest.TestCase):
    def test_default_schedule_is_balanced_and_separate_from_gate(self):
        seen = set()
        for skill in trials.SKILLS:
            for size in (1, 2, 3):
                rows = list(starts(size, skill, 12))
                self.assertEqual(rows, list(starts(size, skill, 12)))
                self.assertEqual(len(set((slot % 2, level, style) for _, slot, level, style in rows)), 12)
                self.assertEqual(set(slot for _, slot, _, _ in rows), set(range(2 * size)))
                for seed, *_ in rows:
                    self.assertNotIn(seed, seen)
                    self.assertGreaterEqual(seed, 1 << 96)
                    seen.add(seed)

    def setUp(self):
        self.frame = Frame(0, Car(3, 1, (0, 0, 17), (0, 0, 0), 0, 50), (), (0, 0, 94), (0, -950, 0))
        self.sim = SimpleNamespace(frame=lambda i: self.frame)
        self.rows = Counter()
        self.actions = [Controls(), Controls(throttle=-1, steer=1, jump=True, handbrake=True)]
        self.probe = GroundProbe(lambda frames, reset: self.actions, 3, self.rows)

    def test_decisions_are_only_measured_for_grounded_target_before_contact(self):
        for car in (self.frame.me, replace(self.frame.me, grounded=False), replace(self.frame.me, demolished=True)):
            frames = [self.frame, replace(self.frame, me=car)]
            self.assertIs(self.probe(frames, True), self.actions)
        self.probe.touched = True
        self.probe([self.frame, self.frame], False)
        self.assertEqual(self.rows, Counter(actions=1, reverse=1, right=1, jump=1, handbrake=1))

    def test_terminal_contact_in_actual_run_skill_loop(self):
        play = trials._play
        self.probe.play = lambda *args, **kw: iter([(4, False, [True, False, False, True])])
        with (patch.object(trials, "Simulation", return_value=self.sim), patch.object(trials, "reset_skill"),
              patch.object(trials, "_play", self.probe.watch)):
            # The diagnostic records a contact even if the trial has no
            # evidence of steering or a clean, uncontested shot.
            self.assertFalse(trials.run_skill(2, 1, 3, "ground", self.probe, None))
        self.assertIs(play, trials._play)
        self.assertEqual(self.rows, Counter(first=1, touch=1, first_shot=1))

    def test_later_contacts_never_count_as_first(self):
        steps = [(4, False, [True, False, False, False]), (4, False, [False, False, False, True])]
        self.probe.play = lambda *args: iter(steps + steps)
        self.assertEqual(list(self.probe.watch(self.sim)), steps + steps)
        self.assertEqual(self.rows, Counter(touch=1, first_shot=1))
