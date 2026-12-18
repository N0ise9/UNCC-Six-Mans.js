"""Exercise scheduling, real physics, attribution and checkpoint reporting."""
from collections import Counter
from random import Random
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from arena import Controls
import neural_drills as drills
from neural_examples import Examples
from neural_play import Arena
from neural_trials import SKILLS
from simulation import Simulation


class DrillTests(TestCase):
    def test_every_drill_reaches_terminal_credit_in_every_mode(self):
        weights = {"live": {}, "prior": {}, "timing": {}, "replays": {}}
        shortened = set()
        for size in (1, 2, 3):
            arena = Arena(size, Random(42 + size), "mechanics")
            for name in drills.MODULES:
                with self.subTest(size=size, name=name):
                    with patch.object(arena.schedule, "next", return_value=name):
                        arena.reset(weights, [], [], {})
                    for tick in range(90):
                        reward, done, target = arena.act(Controls(throttle=1., jump=tick == 2, boost=tick < 10))
                        self.assertTrue(np.isfinite(reward))
                        self.assertEqual(target, [-1] * 8)
                        if arena.drill.finished:
                            self.assertTrue(done)
                        if done:
                            break
                    self.assertTrue(done)
                    self.assertEqual(arena.stats[f"drill_{name}_{size}"], 1)
                    if tick < 89:
                        shortened.add(drills.MODULES[name])
        self.assertIn(drills.neural_freestyle, shortened)
        self.assertIn(drills.neural_air, shortened)

    def test_guaranteed_coverage_without_displacing_core_episodes(self):
        rng = Random(5)
        self.assertEqual(len(drills.MODULES), 76)
        self.assertEqual(sum(len(m.SKILLS) for m in drills.GROUPS), len(drills.MODULES))
        self.assertCountEqual((*drills.FOUNDATIONS, *drills.MECHANICS), drills.MODULES)
        self.assertFalse(set(drills.MODULES).intersection(SKILLS))
        for lane, group in drills.LANES.items():
            plan = drills.Schedule()
            for _ in range(2):
                picks = []
                focused = []
                while len(picks) < len(group) * 2:
                    pair = [plan.next(lane, rng), plan.next(lane, rng)]
                    if lane != "mechanics" and plan.rounds % 4 == 0:
                        self.assertIsNone(pair[0])
                        focused.append(pair[1])
                    else:
                        picks.extend(pair)
                if lane != "mechanics":
                    self.assertEqual(set(focused), set(drills.FOCUS))
                self.assertEqual(picks[::2], [None] * len(group))
                self.assertCountEqual(picks[1::2], group)

    def test_levels_use_recent_attempts_and_mode_totals_survive_restore(self):
        c = Counter()
        for won in (True, False):
            for i in range(60):
                stats = Counter()
                drills.record(stats, "wave_dash", i % 3 + 1, won)
                drills.adapt(c, stats)
                c.update(stats)
            level = drills.levels(c)["wave_dash"]
            self.assertTrue(.9 < level <= 1 if won else 0 < level < .3)
        report = {e["name"]: e for e in drills.report(Counter(dict(c)))}
        row = report["wave_dash"]
        self.assertEqual((row["attempts"], row["successes"]), (120, 60))
        self.assertEqual(row["byMode"], [dict(size=k, attempts=40, successes=20) for k in (1, 2, 3)])
        self.assertEqual(report["demo"]["attempts"], 0)
        self.assertEqual(report["demo"]["level"], 0.)

    def test_no_idle_or_passive_finishes_and_no_nonfinite_signals(self):
        rng = Random(30)
        for size in (1, 2, 3):
            sim = Simulation(784, size)
            for name in drills.MODULES:
                with self.subTest(name=name, size=size):
                    slot = rng.randrange(2 * size)
                    episode = drills.start(name, {name: (size - 1) / 2}, sim, size, slot, rng)
                    before = sim.neural_frame(slot)
                    for i in range(90):
                        controls = [Controls()] * (2 * size)
                        if episode.override:
                            episode.override(sim, controls, i)
                        self.assertEqual(controls[slot], Controls())
                        done = sim.step_neural(*controls) or i == 89
                        frame = sim.neural_frame(slot)
                        self.assertEqual(episode.step(sim, before, frame, controls[slot], done), (0., False))
                        if done:
                            break
                        before = frame

    def test_train_on_individual_actions_and_count_only_once_when_finished(self):
        weights = {"live": {}, "prior": {}, "timing": {}, "replays": {}}
        field = Arena(1, Random(17), "fundamentals")
        levels = {k: .1 for k in SKILLS}
        field.reset(weights, [], [], levels)
        self.assertIsNone(field.exercise)
        field.schedule.pending = ["speed"]
        field.reset(weights, [], [], levels)
        self.assertEqual(field.exercise, "speed")
        with patch.object(field.drill, "step", return_value=(.15, True)), \
                patch("neural_play.touch_quality", side_effect=AssertionError("generic credit")):
            for _ in range(90):
                _, done, labels = field.act(Controls(throttle=1., boost=True))
                self.assertEqual(labels, [-1] * 8)
                if done:
                    break
                self.assertFalse(field.stats["drill_speed_1"])
        self.assertTrue(done)
        self.assertEqual(field.stats, Counter(episodes=1, drill_speed_1=1, drill_speed_1_won=1))

    def test_failed_proposals_excluded_and_successful_ones_supply_only_controls(self):
        examples = Examples(78, 84)
        self.assertTrue(set(drills.SPECIALISTS).issubset(drills.MODULES))
        with patch.object(drills.Attempt, "step", return_value=(.4, False)):
            self.assertIsNone(examples.specialist("wave_dash"))
        self.assertEqual(examples.count, 0)
        self.assertFalse(examples.specialists)
        for name in ("wave_dash", "speed_flip", "half_flip", "flip_reset", "stall", "ground_dribble"):
            self.assertTrue(any(examples.specialist(name) for _ in range(15)), name)
        self.assertGreater(examples.count, 30)
        self.assertTrue((examples.y[:examples.count] >= 0).all())
        self.assertFalse(examples.kickoff.any() or examples.launch.any())
        self.assertEqual(len(examples.specialists), 6)
        examples.y.fill(-1)  # Simulate the original sequences leaving the ring.
        _, targets = examples.sample(257)
        self.assertTrue((targets[6::11] >= 0).all())
        self.assertTrue((targets[::11] == -1).all())
