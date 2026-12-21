from dataclasses import replace
from math import pi
from unittest import TestCase
from unittest.mock import patch

from arena import Car, Controls, Frame
from neural_reserve import conserve


def support(team=0):
    d = 1 - 2*team
    me = Car(1, team, (0, -d*2100, 17), (0, d*1600, 0), d*pi/2, 22)
    mate = Car(2, team, (0, d*100, 17), (0, d*1020, 0), d*pi/2, 50)
    rival = Car(3, 1-team, (1200, d*3800, 17), (0, -d*600, 0), -d*pi/2, 55)
    return Frame(3., me, (mate, rival), (160, d*860, 93), (35, d*310, 0))


class ReserveTests(TestCase):
    def setUp(self):
        self.action = Controls(throttle=1., boost=True)
        self.frame = support()

    def test_release_when_cruising_while_mate_has_the_play(self):
        for team in (0, 1):
            f = support(team)
            for role in ("last", "second"):
                self.assertTrue(conserve(f, role, self.action))
                rich = replace(f.me, boost=80)
                self.assertFalse(conserve(replace(f, me=rich), role, self.action))
                fast = replace(rich, vel=(0, f.me.direction*2280, 0))
                self.assertTrue(conserve(replace(f, me=fast), role, self.action))
                slow = replace(f.me, vel=(0, f.me.direction*900, 0))
                self.assertFalse(conserve(replace(f, me=slow), role, self.action))
                away = replace(slow, yaw=-slow.yaw)
                self.assertTrue(conserve(replace(f, me=away), role, self.action))

    def test_urgent_cover_pass_and_imminent_pickup_untouched(self):
        f = self.frame
        mate, rival = f.others
        for variant in (replace(f, kickoff=True), replace(f, touched=True),
                        replace(f, ball=(0, -3700, 230)), replace(f, velocity=(0, -1700, 50)),
                        replace(f, ball=(0, 4500, 130)), replace(f, velocity=(0, 1900, 30)),
                        replace(f, others=(rival,)), replace(f, others=(replace(mate, demolished=True), rival)),
                        replace(f, others=(mate, replace(rival, pos=(50, -1500, 17)))),
                        replace(f, pads=((0, -1600, False, 0),))):
            self.assertFalse(conserve(variant, "last", self.action))
        with patch("neural_reserve.outlet_run", return_value={"boost": True}):
            self.assertFalse(conserve(f, "last", self.action))

    def test_only_actual_boost_in_support(self):
        f = self.frame
        for cmd in (Controls(), replace(self.action, jump=True), replace(self.action, handbrake=True)):
            self.assertFalse(conserve(f, "last", cmd))
        for changes in (dict(boost=0), dict(demolished=True), dict(pos=(4050, 0, 800))):
            self.assertFalse(conserve(replace(f, me=replace(f.me, **changes)), "last", self.action))
        for role in ("first", None):
            self.assertFalse(conserve(f, role, self.action))

    def test_air_only_low_boost_climbing_away_from_every_target(self):
        for team in (0, 1):
            f = support(team)
            d = f.me.direction
            flying = replace(f.me, grounded=False, pos=(0, -d*2100, 250), vel=(0, -d*600, 65),
                             yaw=-d*pi/2, pitch=.9)
            self.assertTrue(conserve(replace(f, me=flying), "last", self.action))
            for changes in (dict(pitch=-.8), dict(boost=54), dict(yaw=d*pi/2),
                            dict(vel=(0, -d*600, -450)), dict(pos=(3800, -d*2100, 250))):
                airborne = replace(f, me=replace(flying, **changes))
                self.assertFalse(conserve(airborne, "last", self.action))
            self.assertFalse(conserve(replace(f, me=flying), "first", self.action))
