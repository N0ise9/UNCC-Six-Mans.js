"""The candidate owns the lead-in, jump and flight on the same verified starts."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import torch

from arena import Controls
from neural_air_lessons import HEIGHTS, _start, _trial
from neural_air_probe import _cases, _play, benchmark, benchmark_high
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

    def test_high_cases_verify_pilot_at_height_without_requiring_a_ground_loss(self):
        sim = Simulation(76, 1, reference=True)
        for height in HEIGHTS:
            with self.subTest(height=height), patch("neural_air_probe._trial", wraps=_trial) as trial:
                case, = _cases(sim, 1, 81743, 1, height=height)
                self.assertTrue(all(call.kwargs == {"height": height} for call in trial.call_args_list))
                slot, key, steps, _ = case
                self.assertEqual(key >> 100, 1)
                self.assertGreaterEqual(steps[-1][0].ball[2], height)
                pilot = Pilot(steps)
                good = _play(sim, 1, pilot, *case, height=height)
                self.assertEqual((good["launched"], good["boosted"], good["highTouches"], good["useful"]),
                                 (1, 1, 1, 1))
                ground_only = [(f, replace(c, boost=c.boost and f.me.grounded)) for f, c in steps]
                short = _play(sim, 1, Pilot(ground_only), *case, height=height)
                self.assertEqual((short["launched"], short["boosted"], short["useful"]), (1, 0, 0))
                driver = Pilot()
                missed = _play(sim, 1, driver, *case, height=height)
                self.assertEqual((missed["launched"], missed["boosted"], missed["useful"]), (0, 0, 0))
                self.assertEqual(pilot.frames[0].ball, driver.frames[0].ball)
                self.assertEqual(pilot.frames[0].me.pos, driver.frames[0].me.pos)
                self.assertEqual(round(driver.frames[0].time*15), _start(sim, 1, slot, key, height=height)[0]-3)

    def test_contact_must_be_high_on_both_sides_of_the_collision(self):
        sim = Simulation(76, 1, reference=True)
        height = 1000
        case, = _cases(sim, 1, 81743, 1, height=height)
        slot, _, steps, _ = case
        observe, step = sim.neural_frame, sim.step_neural

        def lower(frame):
            return replace(frame, ball=(*frame.ball[:2], height-1))

        def before(index, clock):
            frame = observe(index, clock)
            return lower(frame) if index == slot and round(frame.time*15) == len(steps)-1 else frame

        def after(*controls):
            goal = step(*controls)
            if sim.frame(slot).touched:
                sim._frames[slot] = lower(sim.frame(slot))
            return goal

        # Keep the physical touchdown and controls identical. Only the measured
        # ball height on one side of the 15 Hz interval drops below the floor.
        for method, update in (("neural_frame", before), ("step_neural", after)):
            with self.subTest(method=method), patch.object(sim, method, update):
                result = _play(sim, 1, Pilot(steps), *case, height=height)
                self.assertEqual((result["firstTouches"], result["highTouches"], result["useful"]), (1, 0, 0))

    def test_selecting_a_high_band_does_not_change_its_starts_or_filter_out_misses(self):
        openings = []

        class Record(Pilot):
            def __call__(self, frames, reset):
                if not self.frames:
                    openings.append(frames[0].ball)
                return super().__call__(frames, reset)

        rows = benchmark_high(Record, cases=2, sizes=(1,), heights=(800, 1000))
        single, = benchmark_high(Record, cases=2, sizes=(1,), heights=(1000,))
        self.assertEqual(rows[1], single)
        self.assertEqual(openings[2:4], openings[4:])
        self.assertEqual(len(set(openings)), 4)
        self.assertEqual([row["height"] for row in rows], [800, 1000])
        for row in rows:
            self.assertEqual((row["cases"], row["pilotUseful"], row["boosted"], row["usefulRate"]), (2, 2, 0, 0))
        for heights in ((), (0,), (1000, 1000), (1300.,), (2000,)):
            with self.assertRaises(ValueError):
                benchmark_high(Record, heights=heights)
