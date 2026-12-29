"""Independent checks of mechanics, team play and supervised samples."""
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Car, Controls, Frame
from neural_examples import Examples
from neural_features import LEGACY_WIDTH, WIDTH
from neural_play import Arena, potential, support_quality, touch_quality
from neural_trials import SKILLS


TEACHER = {"live": {}, "prior": {}, "replays": {}, "timing": {}}


def start(team=0):
    d = 1 - 2 * team
    me = Car(team, team, (0, -150 * d, 17), (0, d * 980, 0), d * pi / 2, 55.)
    return Frame(0., me, (), (0, 0, 93), (0, 0, 0))


class CreditTests(TestCase):
    def test_contact_direction_accuracy_and_immediate_danger(self):
        for team in (0, 1):
            frame = start(team)
            d = frame.me.direction
            shot = replace(frame, touched=True, velocity=(0, 2000 * d, 0))
            wide = replace(shot, velocity=(1800, 2000 * d, 0))
            own = replace(shot, velocity=(0, -2000 * d, 0))
            high = replace(shot, velocity=(0, 2000 * d, 2000))
            self.assertEqual(touch_quality(frame, replace(shot, touched=False)), 0.)
            self.assertLess(touch_quality(frame, own), 0.)
            self.assertGreater(touch_quality(frame, shot), touch_quality(frame, wide))
            self.assertGreater(touch_quality(frame, shot), touch_quality(frame, high))
            self.assertGreater(touch_quality(own, wide), touch_quality(frame, wide))

    def test_outlet_requires_unmarked_teammate(self):
        frame = start()
        side = replace(frame, touched=True, velocity=(2000, 0, 0))
        mate = replace(frame.me, id=2, pos=(1200, 0, 17))
        rival = replace(mate, id=1, team=1, pos=(1320, 0, 17))
        open_pass = touch_quality(frame, replace(side, others=(mate,)))
        self.assertGreater(open_pass, touch_quality(frame, replace(side, others=(mate, rival))))
        self.assertGreater(open_pass, touch_quality(frame, replace(side, others=(rival,))))

    def test_support_beats_crowding_on_teammate_challenge(self):
        frame = start()
        mate = replace(frame.me, id=2, pos=(0, 20, 17))
        crowd = replace(frame, others=(mate,))
        cover = replace(crowd, me=replace(frame.me, pos=(0, -1650, 17)))
        self.assertLess(support_quality(crowd, mate), 0.)
        self.assertGreater(support_quality(cover, mate), 0.)
        self.assertGreater(potential(cover), potential(crowd))
        self.assertEqual(support_quality(replace(crowd, velocity=(0, -2000, 0)), mate), 0.)

    def field(self, lane):
        field = Arena(1, Random(5), lane)
        field.reset(TEACHER, [], [], dict.fromkeys(SKILLS, .1))
        return field

    def test_bounded_contacts_and_result_credit_on_both_sides(self):
        for team, contested in ((0, False), (1, False), (0, True), (1, True)):
            field = self.field("matches")
            field.team = field.slot = team
            field.new_play()
            field.ticks = field.length - 1
            score = (0, 1) if team else (1, 0)
            victory = replace(field.frame, scores=score, touched=True)
            other = replace(field.sim.frame(1-team), scores=score, touched=contested)
            field.touch_budget = .01
            with patch.object(field.sim, "step_neural", return_value=True), \
                    patch.object(field.sim, "frame", side_effect=lambda slot: victory if slot == team else other), \
                    patch("neural_play.touch_quality", return_value=.55):
                initial = field.value
                value, done, _ = field.act(Controls())
                self.assertTrue(done)
                self.assertAlmostEqual(value + initial, 7.0 if contested else 7.01)
                self.assertEqual(field.touch_budget, .01 if contested else 0.)
            field.new_play()
            self.assertEqual(field.touch_budget, .65)

    def test_failure_at_timeout_and_one_success_per_drill(self):
        for success in (False, True):
            field = self.field("fundamentals")
            field.skill = "defense"
            field.ticks = field.length - 2
            field.trial.success = success
            with patch.object(field.trial, "step"):
                first, done, _ = field.act(Controls())
                self.assertFalse(done)
                second, done, _ = field.act(Controls())
            self.assertTrue(done)
            self.assertAlmostEqual(first + .995 * second, .9 if success else -.995 * .18)
            self.assertEqual(field.stats["defense_won"], int(success))


class ExampleTests(TestCase):
    def test_all_six_skills_supply_simulator_verified_examples(self):
        examples = Examples(42)
        observed = [examples.attempt(TEACHER) for _ in range(160)]
        self.assertEqual(set(observed), {None, *SKILLS})
        # A useful instructor needs repeatable ground finishes across the
        # seeded approaches. A single lucky strike would also fill the set.
        self.assertGreaterEqual(observed.count("ground"), 32)
        self.assertGreaterEqual(examples.launch.sum(), 24)
        # Every recorded launch window must include the release and
        # centered second jump, in the order actually simulated.
        presses = examples.y[examples.launch, 5].reshape(-1, 6)
        np.testing.assert_array_equal(presses[:, :5], np.tile([1, 1, 1, 0, 1], (len(presses), 1)))
        self.assertTrue(np.all(examples.y[examples.launch, 2:4][4::6] == 1))
        examples.x[:, 0] = examples.launch
        x, _ = examples.sample(256)
        self.assertTrue(np.all(x[::11, 0] == 1))
        self.assertLess(x[:, 0].sum(), 80)

    def test_only_successful_controls_survive_and_masking_preserves_history(self):
        examples = Examples(42, capacity=32)
        self.assertIsNone(examples.sample(4))
        with patch("neural_trials.skill_success", return_value=False):
            self.assertIsNone(examples.attempt(TEACHER))
            self.assertEqual(examples.count, 0)
        for _ in range(35):
            examples.attempt(TEACHER)
        self.assertEqual(examples.count, 32)
        original = examples.x.copy()
        x, y = examples.sample(12)
        self.assertTrue(np.all((y >= 0) & (y <= 2)))
        self.assertTrue(np.all(y[:, 5:] < 2))
        for offset in (0, WIDTH):
            self.assertTrue(np.all(x[::4, offset + 2] == 0))
            self.assertTrue(np.all(x[1::4, offset + 2] == 1))
            self.assertTrue(np.all(x[::4, offset + LEGACY_WIDTH - 8:offset + LEGACY_WIDTH] == 0))
        np.testing.assert_array_equal(examples.x, original)
