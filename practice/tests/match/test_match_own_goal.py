"""Real goals and final control edges in both directions of play."""
from collections import Counter
from dataclasses import replace
from math import pi
from unittest import TestCase
from unittest.mock import patch

from arena import Controls
from match_contact import Jump
from match_guard import incoming
from match_own_goal import protect
from match_rollout import Seat
from match_save_probe import Shot, _field
from tests.match.test_match_kickoff import motor


def approach(side, gap=650., speed=1250., y=-3600., x=0.):
    d = 1-2*side
    return _field(Shot(91, 1, side, (x*d, d*y, 93.), (0., 0., 0.),
                       ((x*d, d*(y+gap), -d*pi/2, speed, 35., 0.),), 0, 0.))


class OwnGoalTests(TestCase):
    def test_final_command_changes_a_real_goal_on_either_team(self):
        for side in (0, 1):
            for gap, speed, y in ((650., 1250., -3600.), (900., 1650., -4570.)):
                for guard in (False, True):
                    sim = approach(side, gap, speed, y)
                    changed = 0
                    for _ in range(39):
                        f = sim.neural_frame(side)
                        action = Controls(1., boost=True)
                        safer = protect(f, action) if guard else None
                        changed += safer is not None
                        commands = [Controls(), Controls()]
                        commands[side] = safer or action
                        if sim.step_neural(*commands):
                            break
                    self.assertEqual(sim.frame(side).scores[1-side], int(not guard))
                    if guard:
                        self.assertTrue(0 < changed < 12)

    def test_no_veto_for_existing_threat_or_upfield_clearance(self):
        for side in (0, 1):
            f = approach(side).neural_frame(side)
            d = f.me.direction
            clear = replace(f.me, pos=(0., -4250.*d, 17.), yaw=d*pi/2, vel=(0., d*1250., 0.))
            shot = replace(f, velocity=(0., -1100.*d, 0.))
            self.assertTrue(incoming(shot))
            for frame in (shot, replace(f, me=clear), replace(f, kickoff=True),
                          approach(side, x=1750.).neural_frame(side)):
                self.assertIsNone(protect(frame, Controls(1., boost=True)))

    def test_cancel_power_dodge_and_hold_replacement_between_decisions(self):
        for side in (0, 1):
            f = approach(side, 500.).neural_frame(side)
            seat = Seat.__new__(Seat)
            seat.motor = motor()
            seat.weights = (None,)*14
            seat.rng = None
            seat.preview = seat.routing = seat.precise = seat.lanes = True
            seat.clear()
            seat.key, seat.left, seat.previous = "power_shot", 2, f
            jump = Jump(f.time, 3, 31, -1., 0., True)
            counts = Counter()

            def attack(*args, **kwargs):
                seat.motor.sequence = jump
                return jump.command(f)
            with patch("match_rollout.match_attack.opportunity", return_value=None), \
                    patch.object(seat.motor, "act", side_effect=attack):
                action = seat.drive(f, counts, Counter())
            self.assertEqual(counts["ownGoalInterventions"], 1)
            self.assertFalse(action.jump or action.boost)
            self.assertIsNone(seat.motor.sequence)
            self.assertIsNone(seat.proposal)
            for i in range(1, 8):
                self.assertEqual(seat.motor.refine(replace(f, time=f.time+i/120.)), action)
            self.assertEqual(seat.left, 0)
