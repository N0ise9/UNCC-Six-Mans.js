"""Role-specific match routes and handoffs, independent of the simulator."""
from dataclasses import replace
from math import dist, pi
from unittest import TestCase

from arena import Car, Frame
from match_support import support_target


def car(i, x, y, vx=0., vy=0., team=0):
    return Car(i, team, (x, y, 17.), (vx, vy, 0.), pi/2, 45.)


FIRST = car(10, 0., 1300., vy=1000.)
SECOND = car(20, -630., -570., vy=650.)
THIRD = car(30, 10., -1280., vy=400.)
FIELD = Frame(12., SECOND, (FIRST, THIRD), (0., 1750., 93.), (0., 150., 0.))


def target(frame=FIELD, rank=1, point=None, **kwargs):
    return support_target(frame, rank, FIRST.id, point or frame.ball, **kwargs)


def mirror(vec):
    return -vec[0], -vec[1], vec[2]


def reverse(frame):
    def flip(c):
        return replace(c, team=1-c.team, pos=mirror(c.pos), vel=mirror(c.vel), yaw=c.yaw+pi)
    return replace(frame, me=flip(frame.me), others=tuple(map(flip, frame.others)),
                   ball=mirror(frame.ball), velocity=mirror(frame.velocity))


class Support(TestCase):
    def test_second_stays_available_while_third_covers(self):
        receive = target()
        last = target(replace(FIELD, me=THIRD, others=(FIRST, SECOND)), 2)
        doubles = target(replace(FIELD, others=(FIRST,)))
        self.assertLess(receive[0], -1000.)
        self.assertLess(abs(last[0]), 500.)
        self.assertLess(last[1], doubles[1])
        self.assertLess(doubles[1], receive[1])
        self.assertLess(receive[1], FIELD.ball[1]-700.)
        self.assertGreater(dist(receive, last), 1500.)
        self.assertEqual(doubles, target(replace(FIELD, others=(FIRST, replace(THIRD, demolished=True)))))
        # A teammate who is beyond the ball can't back up the play.
        self.assertLess(target(replace(FIELD, others=(FIRST, car(30, 0., 2100.))))[1], receive[1])

    def test_request_for_an_outlet_needs_cover_and_space(self):
        receive = target(receiving=True)
        self.assertGreater(receive[1], target()[1]+600.)
        self.assertGreater(abs(receive[0]), 1030.)
        self.assertEqual(mirror(receive), target(reverse(FIELD), receiving=True))
        for f in (replace(FIELD, others=(FIRST,)), replace(FIELD, others=(FIRST, car(30, 0., 2100.))),
                  replace(FIELD, others=(*FIELD.others, car(40, 200., 2450., vy=-1300., team=1)))):
            self.assertEqual(target(f, receiving=True), target(f))

    def test_lead_and_pressure_follow_the_next_play(self):
        closing = car(40, 0., 3180., vy=-1800., team=1)
        leaving = replace(closing, vel=(0., 1800., 0.))
        pressure = target(replace(FIELD, others=(*FIELD.others, closing)))
        released = target(replace(FIELD, others=(*FIELD.others, leaving)))
        self.assertLess(pressure[1], released[1]-300.)
        self.assertGreater(target(point=(0., 2270., 145.))[1], released[1]+250.)
        self.assertLess(target(replace(FIELD, velocity=(0., -1700., 0.)))[1], released[1])

    def test_cut_pass_changes_receiving_side(self):
        rival = car(40, -1100., 1260., team=1)
        self.assertLess(target()[0], 0.)
        covered = replace(FIELD, others=(*FIELD.others, rival))
        self.assertGreater(target(covered)[0], 0.)
        self.assertEqual(target(covered), target(replace(covered, others=covered.others[::-1])))

    def test_cross_and_goal_bound_shot_have_separate_coverage(self):
        cross = replace(FIELD, ball=(2700., -3850., 93.), velocity=(-1500., 0., 0.),
                        me=car(20, 820., -3010.), others=(car(10, 2470., -3610.), car(30, -700., -4400.)))
        near, far = target(cross), target(cross, 2)
        self.assertGreater(near[0], 870.)
        self.assertLess(far[0], 0.)
        self.assertLess(far[1], near[1])
        self.assertGreater(dist(near, cross.ball), 1000.)
        shot = replace(cross, ball=(1100., -3000., 130.), velocity=(-800., -2000., -20.))
        save = target(shot, 2, danger=True)
        self.assertAlmostEqual(save[0], 424.)
        self.assertLess(save[1], -4500.)
        self.assertGreater(dist(target(shot, danger=True), save), 1300.)

    def test_aborting_the_race_steers_out_of_the_challenge(self):
        f = replace(FIELD, me=car(20, 0., 1320., vy=1930.), others=(car(10, 330., 1650.), THIRD))
        turn = target(f, yielding=True)
        self.assertGreater(abs(turn[0]), 1000.)
        self.assertLessEqual(turn[1], f.me.pos[1])
        self.assertNotEqual(turn, target(f))
        # When rotating back from ahead of the ball, don't cut through it.
        retreat = replace(f, me=car(20, 0., 2880., vy=-1450.), others=(FIRST,))
        wide = target(retreat, yielding=True)
        self.assertGreater(abs(wide[0]), 850.)
        self.assertGreater(wide[1], retreat.ball[1])

    def test_mirror_including_near_wall_exit(self):
        wall = replace(FIELD, me=car(20, 3500., 2020., vy=-1700.), ball=(3460., 1160., 93.))
        self.assertLess(target(wall, yielding=True)[0], 2900.)
        for f in (FIELD, wall, replace(FIELD, ball=(2010., -4700., 170.))):
            for rank in (1, 2):
                for opts in ({}, dict(danger=True), dict(yielding=True)):
                    actual = target(f, rank, **opts)
                    self.assertEqual(mirror(actual), target(reverse(f), rank, **opts))
                    x, y, z = actual
                    self.assertLessEqual(abs(x)+abs(y), 7740.)
                    self.assertEqual(z, 0.)
