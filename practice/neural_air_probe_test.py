"""The candidate owns the lead-in, jump and flight on the same verified starts."""
from unittest import TestCase

import torch

from arena import Controls
from neural_air_lessons import _start
from neural_air_probe import _cases, _play, benchmark
from neural_features import V3_WIDTH, V4_WIDTH, V5_WIDTH, WIDTH
from neural_model import NeuralTeam
from simulation import Simulation


class Pilot:
    def __init__(self, steps=()):
        self.history = {}
        self.steps = steps
        self.frames = []

    def __call__(self, frames, reset):
        frame, = frames
        tick = round(frame.time * 15)
        self.frames.append(frame)
        return [self.steps[tick][1] if tick < len(self.steps) else Controls()]


class AirProbeTests(TestCase):
    def test_same_winnable_starts_and_no_forced_jump_or_boost(self):
        sim = Simulation(76, 2, reference=True)
        cases = list(_cases(sim, 2, 81743, 2))
        self.assertEqual([case[0] for case in cases], [0, 1])
        for slot, key, steps, launch in cases:
            self.assertEqual(key >> 96, 1)
            lead = _start(sim, 2, slot, key)[0]
            pilot = Pilot(steps)
            good = _play(sim, 2, pilot, slot, key, steps, launch)
            self.assertEqual((good["onTime"], good["highTouches"], good["useful"]), (1, 1, 1))
            driver = Pilot()
            missed = _play(sim, 2, driver, slot, key, steps, launch)
            self.assertEqual((missed["launched"], missed["highTouches"], missed["useful"]), (0, 0, 0))
            opening = driver.frames[0]
            self.assertEqual(round(opening.time*15), lead - 3)
            self.assertLessEqual(lead, launch)
            self.assertEqual(opening.ball, pilot.frames[0].ball)
            self.assertEqual(opening.me.pos, pilot.frames[0].me.pos)
            self.assertNotEqual(driver.frames[4].me.pos, pilot.frames[4].me.pos)

    def test_model_uses_its_own_previous_controls_with_real_uncued_history(self):
        rows = []

        class Actor:
            def action_logits(self, x):
                rows.append(x[0])
                logits = torch.zeros((1, 8, 3))
                logits[:, :5, 1] = 1.
                logits[:, 0, 0] = 2.
                return logits

        result, = benchmark(lambda: NeuralTeam(Actor()), cases=1, sizes=(1,))
        self.assertEqual((result["cases"], result["pilotUseful"], result["usefulRate"]), (1, 1, 0))
        self.assertEqual(rows[0][V3_WIDTH+8].item(), 1.)
        self.assertEqual(rows[1][V3_WIDTH].item(), -1.)
        torch.testing.assert_close(rows[2][WIDTH:], rows[0][:WIDTH])
        for offset in (0, WIDTH):
            self.assertFalse(any(row[offset+V4_WIDTH:offset+V5_WIDTH].any() for row in rows))

    def test_modes_are_reproducible_independently(self):
        first, second = benchmark(Pilot, cases=1, sizes=(1, 2))
        self.assertEqual(second, benchmark(Pilot, cases=1, sizes=(2,))[0])
        for row in (first, second):
            self.assertEqual(row["highTouchRate"], 0)
        with self.assertRaises(ValueError):
            benchmark(Pilot, cases=0)
