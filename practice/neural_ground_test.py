"""First touches and controlled follow-through in both attacking directions."""
from random import Random
from unittest import TestCase

from arena import Controls
import neural_ground as ground
from simulation import Simulation


def drive(i, drill):
    name = drill.skill
    turn = -drill.side * drill.start.me.direction
    if name in ground.FLICKS:
        return Controls(throttle=int(i % 5 == 0), jump=i in (7, 11), pitch=-1 if 7 <= i <= 11 else 0)
    if name == "ground_dribble":
        return Controls(throttle=int(i % 2 == 0))
    if name == "pacing":
        return Controls(throttle=-1 if i < 3 else 1)
    if name == "pathing":
        return Controls(throttle=1., steer=turn if i == 0 else 0.)
    if name in ("powerslide", "car_control"):
        release, counter, handbrake = (7, 3, 12) if name == "powerslide" else (6, 0, 2)
        steer = turn if i < release else -turn if i < release + counter else 0
        return Controls(throttle=1., steer=steer, handbrake=i < handbrake, boost=i >= release)
    return Controls(throttle=1., boost=name in ("speed", "placement", "direction"))


class GroundTests(TestCase):
    def setUp(self):
        self.sim = Simulation(412)

    def attempt(self, name, seed, slot=0, controls=drive):
        sim = self.sim
        drill = ground.reset(sim, 1, slot, name, Random(seed), 0.)
        before = sim.neural_frame(slot)
        total = 0.
        success = False
        for i in range(90):
            actions = [Controls(), Controls()]
            actions[slot] = controls(i, drill)
            done = sim.step_neural(*actions) or i == 89
            frame = sim.neural_frame(slot)
            bonus, ok = drill.step(sim, before, frame, actions[slot], done)
            self.assertGreaterEqual(bonus, 0.)
            total += bonus
            self.assertLessEqual(total, 1.20001)
            if ok:
                self.assertFalse(success)
                self.assertTrue(drill.contact)
                success = True
            if done or drill.closed:
                break
            before = frame
        return success

    def test_drives_on_both_sides(self):
        for slot in (0, 1):
            for name in ground.SKILLS:
                if name in ground.FLICKS[1:]:
                    continue
                with self.subTest(slot=slot, name=name):
                    self.assertTrue(any(self.attempt(name, n, slot) for n in (2, 0, 1, 4, 9)))

    def test_plain_flick_is_not_a_delayed_or_angled_one(self):
        for variant in ground.FLICKS[1:]:
            for n in (0, 2, 3):
                self.assertFalse(self.attempt(variant, n))

    def test_holding_boost_cannot_win_conservation_and_idle_does_not_score(self):
        for seed in (1, 2):
            for name in ground.SKILLS:
                self.assertFalse(self.attempt(name, seed, controls=lambda *_: Controls()), name)
            self.assertFalse(self.attempt("boost", seed, controls=lambda *_: Controls(throttle=1., boost=True)))
            self.assertFalse(self.attempt("pacing", seed, controls=lambda *_: Controls(throttle=1.)))
