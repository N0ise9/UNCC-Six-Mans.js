"""Post-contact physics can veto an otherwise valid Academy maneuver."""
from dataclasses import replace
from math import pi
from types import SimpleNamespace
from unittest import TestCase

from academy_deflections import Deflections
from arena import Car, Frame
from neural_joint import Pass


def frame(team, *, x=0., y=-4200., z=93.15, vx=0., vy=1300., vz=0., spin=None):
    d = 1 - 2*team
    car = Car(2, team, (x, d*(y-135.), 17.), (0., d*840., 0.), d*pi/2, 50.)
    return Frame(.75, car, (), (x, d*y, z), (vx, d*vy, vz), touched=True, spin=spin)


class DeflectionTests(TestCase):
    def test_save_changes_real_goal_to_safe_exit_in_either_direction(self):
        for team in (0, 1):
            incoming = frame(team, vy=-1800.)
            for skill in ("defense", "squishy_save", "low_boost_save"):
                for safe in (frame(team), frame(team, y=-5000., vy=0., vx=2950.)):
                    trial = Deflections(skill, record=True)
                    self.assertFalse(trial.observe(incoming, safe, 2, True))
                    self.assertTrue(trial.flight.direct)
                    self.assertFalse(trial.flight.scored)
                    self.assertEqual(len(trial.flight.path), 45)
                    self.assertEqual(trial.flight.seconds, 3.)
                trial = Deflections(skill)
                self.assertIn("miss", trial.observe(frame(team, x=2450., vy=-1800.), frame(team), 1, True))
                self.assertFalse(trial.flight.direct)
                self.assertFalse(trial.flight.path)

    def test_sustained_save_uses_original_threat_and_no_duplicate_flight(self):
        trial = Deflections("save", record=True)
        block = frame(0)
        self.assertFalse(trial.observe(frame(0, vy=-1700.), block, 1, False))
        self.assertFalse(trial.observe(block, replace(block, time=1.15, touched=False), 1, True))
        self.assertIsNone(trial.flight)

    def test_dangerous_goal_mouth_and_own_goal_fail(self):
        for team in (0, 1):
            incoming = frame(team, vy=-1700.)
            for ball, reason in ((frame(team, y=-5000., vy=390.), "escape"),
                                 (frame(team, y=-4300., vy=-800.), "own goal")):
                trial = Deflections("defense", record=True)
                self.assertIn(reason, trial.observe(incoming, ball, 3, True))
                self.assertFalse(trial.flight.direct or trial.flight.scored)
                self.assertEqual(len(trial.flight.path), round(15*trial.flight.seconds))

    def test_forward_speed_at_contact_cannot_cover_an_immediate_rebound(self):
        for team in (0, 1):
            for skill in ("reaction", "trajectory", "positioning", "challenge", "fake_challenge",
                          "backboard_clear", "pass_play"):
                trial = Deflections(skill)
                impact = frame(team, y=4200., x=1800., vy=2500.)
                self.assertTrue(trial.observe(frame(team), impact, 1, True))
                self.assertFalse(trial.flight.direct)
                self.assertFalse(Deflections(skill).observe(frame(team), frame(team), 1, True))

    def test_shot_after_reception_needs_actual_finish(self):
        passing = SimpleNamespace(retained=False, carried=False, shot=True)
        for team in (0, 1):
            trial = Deflections("joint_pass")
            before = frame(team, y=1000.)
            self.assertTrue(trial.observe(before, frame(team, y=1000., vx=950., vy=2000.), 2, True, passing))
            self.assertFalse(trial.observe(before, frame(team, y=1000., vy=2000.), 2, True, passing))
            self.assertFalse(Deflections("pass_play").observe(before, frame(team, vy=0.), 2, True))
            carry = SimpleNamespace(carried=True, retained=False, shot=False)
            self.assertFalse(trial.observe(before, frame(team, vy=0.), 3, True, carry))

    def test_relay_shot_cannot_bypass_flight_check_through_onward(self):
        # The third player shoots a rolling pass. A straight-line estimate
        # sees the same shot for both spins. Only one will actually go in.
        for team in (0, 1):
            d = 1 - 2*team
            for spin, vx, vy, miss in ((6., 320., 1800., True), (-6., 320., 1800., False),
                                       (0., 0., 860., False)):
                passing = Pass(SimpleNamespace(size=3))
                passing.receiver, passing.ticks = 1, 10
                incoming = frame(team, y=1020., vy=1200.)
                outgoing = frame(team, y=1100., vx=vx, vy=vy, spin=(0., spin, 0.))
                before = [replace(incoming, me=replace(incoming.me, id=i), touched=False) for i in range(3)]
                after = [replace(outgoing, me=replace(outgoing.me, id=i), touched=i == 2) for i in range(3)]
                launch = replace(incoming.me, pos=(0., d*620., 17.), vel=(0., d*610., 0.))
                passing.delivery = 0, (0., d*100., 93.15), (0., d*1500., 0.), [launch]*3
                passing.actions, passing.runs, passing.inactive = [3]*3, [0]*3, [0]*3
                passing._relay(2, before, after, [0.]*3)
                self.assertTrue(passing.onward)
                self.assertEqual(passing.shot, vy == 1800.)
                # Academy observes from the sender's slot, not the shooter.
                reason = Deflections("joint_pass").observe(before[0], after[0], 3, True, passing)
                self.assertEqual(bool(reason), miss)
