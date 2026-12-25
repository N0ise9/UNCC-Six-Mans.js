"""Controlled passing is measured from the receiver's live run on both teams."""
from dataclasses import replace
from math import pi
from types import SimpleNamespace
from unittest import TestCase

from academy_execution import Execution
from academy_tactic_checks import observe
from arena import Car, Controls, Frame
from neural_joint import Pass


class JointGradingTests(TestCase):
    @staticmethod
    def run_after_catch(team, samples):
        d = 1 - 2*team
        # Receiver and ball start together at midfield after a clean pass.
        car = Car(3, team, (0., -80.*d, 17.), (0., 0., 0.), d*pi/2, 25.)
        start = Frame(1., car, (), (0., 0., 93.), (0., 200.*d, 0.))
        before = [replace(start, me=replace(car, id=1)), start]
        task = SimpleNamespace(size=2, slot=team, outlet=team+2, success=True, turned=True, first=.5,
                               pass_failure="")
        passing = Pass(task)
        passing.receiver, passing.released = 1, True
        passing.start, passing.origin = car, start.ball
        sim = SimpleNamespace(frame=lambda _: start)
        for tick, (y, vy, gap) in enumerate(samples, 1):
            receiver = replace(car, pos=(0., (y-gap)*d, 17.), vel=(0., vy*d, 0.))
            after = [replace(f, time=1.+tick/15, ball=(0., y*d, 93.), velocity=(0., vy*d, 0.))
                     for f in before]
            after[1] = replace(after[1], me=receiver)
            passing.step(sim, before, after, [Controls(), Controls(1.)], False)
            before = after
        return passing, before[0]

    def test_backward_motion_cannot_earn_retention_or_carry(self):
        for team in (0, 1):
            for case in ("backward", "retreat", "advance"):
                sign = -1 if case == "backward" else 1
                samples = [(sign*20.*tick, sign*300., 80.) for tick in range(1, 13)]
                if case == "retreat":
                    samples[-1] = (200., -300., 80.)
                passing, frame = self.run_after_catch(team, samples)
                self.assertEqual(passing.retained, case == "advance")
                self.assertFalse(passing.carried)
                checks = Execution("joint_pass")
                observe(checks.check, "joint_pass", passing, frame, frame, Controls(), passing.retained)
                result, reason = next(v for k, v in checks.rows.items() if "0.8 s" in k)
                self.assertEqual(result, 2 if case == "advance" else 1)
                if case != "advance":
                    self.assertIn("0.8 s", reason)

    def test_loose_travel_and_recovery_do_not_count_as_one_carry(self):
        for team in (0, 1):
            samples = [(80.*i, 1200., 320.) for i in range(1, 4)]
            samples.extend((240.+20.*i, 300., 80.) for i in range(1, 9))
            short, _ = self.run_after_catch(team, samples)
            self.assertEqual(short.control, 8)
            self.assertFalse(short.carried)
            long, _ = self.run_after_catch(team, [(55.*i, 825., 80.) for i in range(1, 9)])
            self.assertTrue(long.carried)

    def test_relay_cannot_send_a_controlled_ball_back_downfield(self):
        for team in (0, 1):
            for sign in (-1, 1):
                d = 1 - 2*team
                receiver = Car(5, team, (0., 740.*d, 17.), (0., sign*300.*d, 0.), d*pi/2, 20.)
                hit = Frame(1., receiver, (), (0., 800.*d, 93.), (0., sign*300.*d, 0.), touched=True)
                before = replace(hit, velocity=(0., 1200.*d, 0.), touched=False)
                passing = Pass(SimpleNamespace(size=3))
                passing.receiver, passing.ticks = 1, 9
                origin = replace(receiver, pos=(0., 200.*d, 17.), vel=(0., 0., 0.))
                passing.delivery = 0, (0., 0., 93.), (0., 1200.*d, 0.), [origin]*3
                passing.actions, passing.runs, passing.inactive = [3]*3, [0]*3, [0]*3
                passing._relay(2, [before]*3, [hit]*3, [0.]*3)
                self.assertEqual(passing.onward, sign > 0)
