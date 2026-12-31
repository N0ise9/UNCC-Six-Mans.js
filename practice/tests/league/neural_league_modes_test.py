"""Training mode rotation and checkpoint continuity, without simulation."""
from collections import Counter
from unittest import TestCase

from league_modes import configure, next_mode


class Modes(TestCase):
    def test_unconfigured_checkpoint_preserves_legacy_schedule(self):
        report = dict(waves=11)
        self.assertEqual(next_mode(report), 3)
        self.assertEqual(report, dict(waves=11))
        configure(report)
        self.assertEqual(report["duelFocusSince"], 11)
        self.assertEqual(next_mode(report), 1)
        configure(report, focus=False)
        self.assertEqual(next_mode(report), 3)
        self.assertNotIn("duelFocusSince", report)
        report["waves"] += 1
        configure(report)
        self.assertEqual(report["duelFocusSince"], 12)

    def test_resume_and_rejected_steps_do_not_restart_the_cycle(self):
        report = dict(waves=25001, updates=25000, rejected=1)
        sequence = []
        for i in range(240):
            report = report.copy()
            configure(report)
            sequence.append(next_mode(report))
            report["waves"] += 1
            report["rejected" if i % 3 else "updates"] += 1
        self.assertEqual(report["duelFocusSince"], 25001)
        self.assertEqual(sequence[:4], [1, 2, 1, 3])
        self.assertEqual(Counter(sequence), {1:120, 2:60, 3:60})
        for i in range(len(sequence)-3):
            self.assertEqual(Counter(sequence[i:i+4]), {1:2, 2:1, 3:1})
        # A warmup exercise sampling every fifth wave still sees all modes.
        self.assertEqual(Counter(sequence[::5]), {1:24, 2:12, 3:12})

    def test_malformed_clocks_cannot_silently_change_modes(self):
        for bad in (-1, True, None, 2.5, "4"):
            with self.subTest(waves=bad), self.assertRaises(ValueError):
                configure(dict(waves=bad))
        for bad in (-1, True, None, 2.5, "4", 6):
            with self.subTest(start=bad), self.assertRaises(ValueError):
                configure(dict(waves=5, duelFocusSince=bad))
        with self.assertRaises(ValueError):
            configure(dict(waves=0), focus=1)
