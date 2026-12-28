"""Ownership, actual approaches, handoffs and the Stage 6 denominator."""
from collections import Counter
from dataclasses import replace
from math import pi
import unittest

from arena import Car, Frame
from match_policy import INDEX, read
from match_rotation import Rotation
from match_rollout import Seat, safe_detour
from match_train import stage_test


def car(i, x, y, vx=0., vy=0., yaw=pi/2):
    return Car(i, 0, (x, y, 17.), (vx, vy, 0.), yaw, 48.)


def field(*team):
    return Frame(0., team[0], team[1:], (0., 0., 93.), (0., 0., 0.))


class RotationTests(unittest.TestCase):
    def setUp(self):
        self.first = car(0, 0., -420., vy=1160.)
        self.other = car(2, 490., 0., vx=-1050., yaw=pi)
        self.goalie = car(4, 100., -3200., vy=650.)
        self.rotation = Rotation()
        self.counts = Counter()

    def see(self, *cars, danger=False):
        return self.rotation.observe(field(*cars), danger, self.counts)

    def test_two_chasers_one_owner_and_one_responsible_car(self):
        team = self.first, self.other, self.goalie
        roles, extra = self.see(*team)
        self.assertEqual([roles[c.id].rank for c in team], [0, 1, 2])
        self.assertTrue(roles[2].yielding)
        self.assertEqual(extra, (2,))
        self.assertEqual([self.counts[k] for k in ("doubleCommits", "extraChallengers",
                                                    "crowdedTicks", "rotationSamples")], [1]*4)
        self.assertEqual(roles[2].leader, 0)
        self.rotation.clear()
        flipped, again = self.see(self.other, self.goalie, self.first)
        self.assertEqual(roles, flipped)
        self.assertEqual(extra, again)

    def test_retreat_crossing_and_parked_cars_are_not_challengers(self):
        for second in (car(2, 380., 0., vx=900., yaw=0.),
                       car(2, 340., 0., vy=1200.), car(2, 300., 0.)):
            _, extra = self.see(self.first, second, self.goalie)
            self.assertFalse(extra)
        self.assertEqual(self.counts["crowdedTicks"], 3)
        self.assertEqual(self.counts["doubleCommits"], 0)
        third = car(4, -505., 0., vx=1000., yaw=0.)
        self.assertEqual(set(self.see(self.first, self.other, third)[1]), {2, 4})
        self.assertEqual(self.counts["doubleCommits"], 1)
        self.assertEqual(self.counts["extraChallengers"], 2)

    def test_reassign_when_leader_aborts_or_is_demolished(self):
        self.see(self.first, self.other, self.goalie)
        abort = replace(self.first, yaw=-pi/2, vel=(0., -1050., 0.))
        roles, extra = self.see(abort, self.other, self.goalie)
        self.assertEqual(roles[2].rank, 0)
        self.assertFalse(extra)
        roles, _ = self.see(self.first, replace(self.other, demolished=True), self.goalie)
        self.assertEqual(set(roles), {0, 4})
        self.assertEqual(roles[4].rank, 1)
        kickoff = replace(field(self.first, self.other), kickoff=True)
        self.assertEqual(self.rotation.observe(kickoff, False, self.counts), ({}, ()))
        self.assertIsNone(self.rotation.leader)
        self.assertEqual(self.counts["rotationSamples"], 3)

    def test_carry_takes_priority_and_defensive_cover_stays_available(self):
        carrier = car(2, 0., -185., vy=740.)
        teammate = car(0, -165., 0., vx=1200., yaw=0.)
        f = replace(field(teammate, carrier, self.goalie), velocity=(0., 720., 0.))
        roles, extra = self.rotation.observe(f, False, self.counts)
        self.assertEqual(roles[2].rank, 0)
        self.assertEqual(extra, (0,))
        self.assertEqual(read(f, assignment=roles[0]).role, 1)
        self.assertLess(read(f, assignment=roles[0]).bias[INDEX["challenge"]], -100)
        self.assertFalse(safe_detour(f, (1240., -1450., 0.), roles[0]))
        danger = replace(f, ball=(0., -3500., 93.), velocity=(0., -1400., 0.),
                         others=(carrier, car(4, 0., -4270., vy=900.)))
        roles, _ = self.rotation.observe(danger, True, self.counts)
        self.assertEqual(roles[4].rank, 0)
        self.assertLess(read(danger, assignment=roles[0]).bias[INDEX["save"]], -100)
        keeper = replace(danger, me=danger.others[-1], others=(teammate, carrier))
        self.assertGreater(read(keeper, assignment=roles[4]).bias[INDEX["save"]], -100)

    def test_timing_and_stage_limits(self):
        seat = object.__new__(Seat)
        seat.rows = [[None]*5+[0., 2]]
        seat.charge_approach()
        self.assertLess(seat.rows[0][5], 0.)
        self.assertEqual(seat.rows[0][6], 2)
        row = dict(games=1, actions=360, teamPlays=1, goalsFor=1, doubleCommits=1)
        tests = [dict(counts=row, skills={})]*24
        self.assertFalse(stage_test(6, tests)[0])
        row["rotationSamples"] = 100
        self.assertTrue(stage_test(6, tests)[0])
        row["rotationSamples"] = 99
        self.assertFalse(stage_test(6, tests)[0])
