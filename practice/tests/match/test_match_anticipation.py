"""Simulated opponent and teammate contacts before anyone touches the ball."""
from dataclasses import replace
from math import pi
import unittest

from arena import Car, Controls, Frame
from match_anticipation import next_play, screen
from match_choices import choices
from match_guard import incoming
from match_support import support_target
from match_touch import _field


def shot(d):
    team = int(d < 0)
    me = Car(0, team, (0, -4100*d, 17), (0, 0, 0), d*pi/2, 30)
    lead = Car(1, team, (-1330*d, -3100*d, 17), (0, 600*d, 0), d*pi/2, 30)
    shooter = Car(2, 1-team, (600*d, -1090*d, 17), (0, -1200*d, 0), -d*pi/2, 15)
    return Frame(1., me, (lead, shooter), (600*d, -1800*d, 93), (0., 0., 0.))


def cross(d):
    f = shot(d)
    passer = replace(f.others[1], pos=(2530*d, -2300*d, 17), vel=(-1310*d, 0, 0),
                     yaw=0. if d < 0 else pi)
    mate = Car(3, passer.team, (380*d, -1740*d, 17), (0, -410*d, 0), -d*pi/2, 20)
    return replace(f, ball=(1800*d, -2300*d, 93), others=(f.others[0], passer, mate))


class AnticipationTests(unittest.TestCase):
    def test_move_to_shooting_lane_before_release_then_recheck_actual_ball(self):
        for d in (1, -1):
            f = shot(d)
            self.assertFalse(incoming(f))
            play = next_play(f)
            self.assertEqual(play.striker, 2)
            self.assertTrue(.3 < play.touch < .55)
            self.assertTrue(1.8 < play.shot[-1][0] < 2.3)
            self.assertGreater(play.shot[0][0], play.touch)
            # Check that the projected goal happens physically under the
            # same controls without depending on the screening motor.
            field = _field()
            field.prepare(replace(f, me=f.others[1]))
            hit = field.trial(Controls(1., boost=True), 75)
            self.assertAlmostEqual(hit[0]/120., play.touch, delta=.01)
            actual = incoming(replace(f, ball=hit[1], velocity=hit[2],
                                      spin=field.arena.ball.get_state().ang_vel.as_tuple()))
            self.assertAlmostEqual(actual[-1][0]+75/120., play.shot[-1][0], delta=.035)
            block = screen(f, play)
            self.assertAlmostEqual(block[0]*d, 600., delta=10.)
            cover = support_target(f, 1, 1, f.ball)
            self.assertAlmostEqual(cover[0]*d, 600., delta=10.)
            self.assertLess(cover[1]*d, block[1]*d)
            self.assertFalse(next_play(replace(f, velocity=(520*d, 0, 0))))
            self.assertFalse(next_play(replace(f, kickoff=True)))

    def test_policy_sees_predicted_pressure_without_being_forced_to_dive(self):
        f = shot(1)
        obs, plan, _ = choices(f)
        other = replace(f.others[1], yaw=pi/2)
        normal, released, _ = choices(replace(f, others=(f.others[0], other)))
        self.assertFalse(obs.danger)
        self.assertFalse(normal.danger)
        self.assertGreater(sum(obs.bias > -100.), 1)
        self.assertGreater(plan.features[27], released.features[27])
        self.assertAlmostEqual(obs.state[-12-32+27], plan.features[27])

    def test_contested_touch_turn_away_demolition_and_a_miss_release_the_read(self):
        f = shot(1)
        mate, rival = f.others
        contest = replace(mate, pos=(600, -2510, 17), vel=(0, 1200, 0))
        self.assertIsNone(next_play(replace(f, others=(contest, rival))))
        for other in (replace(rival, angular=(0., 0., 4.)),
                      replace(rival, yaw=pi/2), replace(rival, vel=(0, 900, 0)),
                      replace(rival, demolished=True)):
            self.assertIsNone(next_play(replace(f, others=(mate, other))))
        self.assertIsNone(next_play(replace(f, ball=(765, -1800, 93))))

    def test_mark_receiver_or_offer_an_outlet_only_on_an_open_lane(self):
        for d in (1, -1):
            f = cross(d)
            mate, passer, receiver = f.others
            play = next_play(f)
            self.assertEqual(play.receiver, receiver.id)
            self.assertTrue(.9 < play.arrival < 1.4)
            cover = support_target(f, 1, mate.id, f.ball)
            self.assertLess(cover[1]*d, play.point[1]*d-1200.)
            # A crossing defender cuts off the same pass before the receiver.
            blocker = replace(mate, pos=(920*d, -2300*d, 17), vel=(0, 0, 0), yaw=-d*pi/2)
            self.assertIsNone(next_play(replace(f, others=(blocker, passer, receiver))))
            back = replace(receiver, id=4, pos=(1730*d, 2100*d, 17), vel=(0, 0, 0))
            g = replace(f, me=receiver, others=(mate, passer, back, f.me))
            self.assertEqual(next_play(g), play)
            outlet = support_target(g, 1, passer.id, f.ball, receiving=True)
            self.assertAlmostEqual(outlet[0], play.point[0], delta=5.)
            self.assertLess(outlet[1]*receiver.direction, play.point[1]*receiver.direction)
            # In doubles, an unprotected last car may not abandon its cover.
            g = replace(g, others=(mate, passer, f.me))
            self.assertNotEqual(support_target(g, 1, passer.id, f.ball, receiving=True), outlet)
