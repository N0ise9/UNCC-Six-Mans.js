"""Doubles can offer a pass without sending both teammates after the ball."""
from dataclasses import replace
from unittest import TestCase

from match_plans import plan
from match_policy import read
from neural_intercept import intercepts
from tests.match.test_match_support import FIRST, SECOND, THIRD, FIELD, car, mirror, reverse, target


RIVALS = (car(40, 1600., 4100., team=1), car(50, -1600., 4100., team=1))
DOUBLES = replace(FIELD, others=(FIRST, *RIVALS))


def lane(f, enabled=True, **options):
    point = intercepts(f)[FIRST.id].point
    return target(f, point=point, receiving=True, outlet=enabled, **options)


class DoublesOutlet(TestCase):
    def test_pass_planner_can_use_both_wings_in_both_colors(self):
        for wing in (-1, 1):
            f = replace(DOUBLES, me=replace(SECOND, pos=(wing*630., -570., 17.)))
            x, y, _ = lane(f)
            self.assertEqual(mirror(lane(f)), lane(reverse(f)))
            self.assertGreater(wing*x, 950.)
            self.assertGreater(f.ball[1]-y, 700.)
            self.assertGreater(y, lane(f, False)[1]+500.)
            # At the intended position the first man can actually target
            # the second car, including once it brakes to wait for a pass.
            for enabled in (False, True):
                tx, ty, _ = lane(f, enabled)
                receiver = replace(f.me, pos=(tx, ty, 17.), vel=(0., 0., 0.))
                striker = replace(f, me=FIRST, others=(receiver, *RIVALS))
                option = plan(striker, read(striker)).target("pass_play")
                self.assertEqual(option, (tx, ty, 120.) if enabled else None)

    def test_release_only_for_safe_doubles_possession(self):
        for flag in ("danger", "yielding"):
            self.assertEqual(lane(DOUBLES, **{flag: True}), lane(DOUBLES, False, **{flag: True}))
        self.assertEqual(target(DOUBLES, outlet=True), target(DOUBLES))
        pressure = car(40, 200., 3020., vy=-1450., team=1)
        breakaway = car(40, -300., -600., vy=-800., team=1)
        for frame in (replace(DOUBLES, others=(FIRST, pressure, RIVALS[1])),
                      replace(DOUBLES, others=(FIRST, breakaway, RIVALS[1])),
                      replace(DOUBLES, velocity=(0., -720., 0.)),
                      replace(DOUBLES, ball=(0., -250., 93.)),
                      replace(DOUBLES, me=replace(SECOND, pos=(0., -4100., 17.))),
                      replace(DOUBLES, me=replace(SECOND, pos=(0., 2150., 17.))),
                      replace(DOUBLES, others=(FIRST, replace(THIRD, demolished=True),
                                               *RIVALS, car(60, 0., 4500., team=1))),
                      replace(DOUBLES, others=(FIRST, THIRD, *RIVALS, car(60, 0., 4500., team=1)))):
            self.assertEqual(lane(frame), lane(frame, False))

    def test_rivals_can_cut_the_receiving_lane_after_the_touch(self):
        crossing = (car(40, 3300., 940., vx=-1510., team=1),
                    car(50, -3300., 940., vx=1510., team=1))
        f = replace(DOUBLES, others=(FIRST, *crossing))
        self.assertEqual(lane(f), lane(f, False))
