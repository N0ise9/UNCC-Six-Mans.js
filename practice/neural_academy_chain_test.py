"""The instructor must still hit each ball in native physics, on both teams."""
from math import dist
from random import Random
from unittest import TestCase

from academy_audit import starts
from academy_episode import episode
from academy_metrics import Precision
from arena import Controls
import neural_air
import neural_freestyle
from neural_trials import ground_flight
from simulation import Simulation


class AcademyChains(TestCase):
    def play(self, sim, skill, seed, slot, variant, *, remove=None):
        musty = skill == "ceiling_musty_double"
        module = neural_freestyle if musty else neural_air
        sim.fresh_cars()
        rng = Random(seed)
        size = len(sim._cars) // 2
        drill = module.reset(sim, size, slot, skill, rng, 1., academy=True)
        before = sim.neural_frame(slot)
        precision = Precision(skill, before)
        controls = [Controls()] * (2 * size)
        first = None
        for i, action in enumerate(module.demonstration(skill, before, rng, variant=variant)):
            c = action(before) if callable(action) else action
            if remove == "turn":
                c = Controls(boost=c.boost, pitch=c.pitch)
            elif remove == "pursuit" and first is not None:
                c = Controls(yaw=c.yaw, pitch=c.pitch, jump=c.jump)
            controls[slot] = c
            done = sim.step_neural(*controls)
            after = sim.neural_frame(slot)
            if first is None and after.touched:
                first = i
            precision.observe(before, after, c)
            _, ok = drill.step(sim, before, after, c, done)
            if ok:
                self.assertIsNone(remove, "A missing input still completed the drill")
                self.assertTrue(after.touched)
                if after.me.grounded:
                    # A native wheel reset can briefly set is_on_ground in
                    # free flight. Independently check it was only the ball.
                    self.assertFalse(musty or before.me.grounded)
                    native = sim._cars[slot].get_state()
                    self.assertFalse(native.has_world_contact)
                    self.assertTrue(all(native.wheels_with_contact) and native.has_flip_or_jump())
                    self.assertLessEqual(dist(after.me.pos, after.ball), 155.)
                    self.assertLess(abs(after.me.pos[1]), 4920.)
                    self.assertTrue(300. < after.me.pos[2] < 1750.)
                if musty:
                    self.assertTrue(drill.departed and drill.rolled and drill.chain and drill.bounced)
                    self.assertGreater(drill.burn, 3.)
                else:
                    self.assertTrue(drill.approach.aligned and drill.rebound)
                    self.assertEqual(drill.count, neural_air._TOUCHES[skill] - 1)
                flight = ground_flight(after, record=True)
                self.assertTrue(flight.direct and flight.scored, flight.reason)
                self.assertGreater(flight.path[-1][1] * after.me.direction, 5211.)
                if precision.error() <= 2.:
                    return first
            if done or drill.closed:
                break
            before = after
        return None

    def test_varied_intercepts_finish_both_ways(self):
        sims = [Simulation(42, size) for size in (1, 2, 3)]
        for skill in ("double_touch", "triple_touch", "quad_touch", "ceiling_musty_double"):
            for team in (0, 1):
                with self.subTest(skill=skill, team=team):
                    times = []
                    for seed in range(9):
                        sim = sims[seed % 3]
                        slot = len(sim._cars) - 2 + team
                        for variant in range(3):
                            tick = self.play(sim, skill, seed, slot, variant)
                            if tick is not None:
                                times.append(tick)
                                break
                    self.assertGreaterEqual(len(times), 6)
                    self.assertGreaterEqual(len(set(times)), 2)

    def test_ceiling_return_retimes_pursuit_for_a_direct_finish(self):
        for level, seed, index in ((2, 2026122680, 5), (7, 2026122717, 4),
                                   (7, 2026123101, 4), (7, 2026123101, 5)):
            args = list(starts("ceiling_musty_double", level, seed, 9))[index][1]
            with self.subTest(level=level):
                attempt = episode(*args, variant=2)
                self.assertTrue(attempt["success"])
                self.assertLessEqual(attempt["error"], 2.)

    def test_removing_pursuit_or_turn_does_not_count(self):
        sim = Simulation(42)
        for skill in ("double_touch", "triple_touch", "quad_touch", "ceiling_musty_double"):
            self.assertIsNone(self.play(sim, skill, 0, 0, 0, remove="pursuit"))
            if skill != "ceiling_musty_double":
                self.assertIsNone(self.play(sim, skill, 0, 0, 0, remove="turn"))

    def test_slower_triple_touch_reaches_the_rebound(self):
        # Both starts used to give the first two hits but miss the finish.
        for level, index in ((1, 6), (7, 5)):
            with self.subTest(level=level):
                _, args = list(starts("triple_touch", level, 2026122717, 9))[index]
                result = episode(*args, variant=2)
                self.assertTrue(result["success"])
                self.assertLessEqual(result["error"], 2.)

    def test_trim_preserves_the_rebound_and_direct_finish(self):
        # A landing on the back wall, low rebounds and finishes clipping
        # the bar all produced misses despite accurate horizontal aim.
        cases = (("double_touch", 3, 2026122901, 0), ("triple_touch", 2, 2026122901, 7),
                 ("triple_touch", 7, 2026122901, 4), ("quad_touch", 7, 2026122901, 3),
                 ("quad_touch", 7, 2026122902, 0))
        for skill, level, seed, index in cases:
            with self.subTest(skill=skill, level=level, seed=seed):
                args = list(starts(skill, level, seed, 9))[index][1]
                result = episode(*args)
                self.assertTrue(result["success"])
                self.assertLessEqual(result["error"], 2.)
                # Each setup is observed at the next decision. The actual
                # scoring hit ends the episode and has no next decision.
                self.assertEqual(int(result["states"][:, 8].sum()), neural_air._TOUCHES[skill]-1)
