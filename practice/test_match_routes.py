"""Low-fuel routing decisions from ordinary observations, without live data."""
from collections import Counter
from dataclasses import replace
from math import cos, pi, sin
from unittest import TestCase

from arena import Car, Frame
from match_choices import choices
from match_policy import INDEX
from match_rotation import Rotation
from neural_intercept import HORIZON, intercepts


def approach(d=1):
    team = (1-d)//2
    me = Car(0, team, (370.*d, -3980.*d, 17.), (0., 850.*d, 0.), d*pi/2, 0.)
    opponent = Car(1, 1-team, (3200.*d, 4520.*d, 17.), (0., 0., 0.), -d*pi/2, 50.)
    return Frame(10., me, (opponent,), (90.*d, 0., 93.), (0., 0., 0.),
                 flip_available=True, pads=((0., -2816.*d, False, 0.),))


class MatchRoutes(TestCase):
    def no_route(self, f, role=None):
        obs, plan, _ = choices(f, assignment=role)
        for key in ("boost", "small_pads", "boost_steal"):
            self.assertIsNone(plan.target(key))
            self.assertLess(obs.bias[INDEX[key]], -100)
        self.assertFalse(obs.state[-12:].any())

    def test_empty_car_can_collect_on_long_tied_forecasts_for_both_colors(self):
        for d in (-1, 1):
            f = approach(d)
            self.assertTrue(all(h.time == HORIZON for h in intercepts(f).values()))
            obs, plan, _ = choices(f)
            self.assertEqual(plan.target("small_pads"), (0., -2816.*d, 0.))
            self.assertEqual(obs.state[-12], 1.)
            richer = replace(f, me=replace(f.me, boost=20.))
            prior = choices(richer)[0].bias[INDEX["small_pads"]]
            self.assertGreater(obs.bias[INDEX["small_pads"]], prior+1.)
            self.no_route(replace(f, pads=((2100.*d, -2816.*d, False, 0.),)))

    def test_stolen_missing_or_contested_pad_and_active_ball_play(self):
        f = approach()
        rival = replace(f.others[0], pos=(510., -2816., 17.), vel=(-2200., 0., 0.))
        self.no_route(replace(f, others=(rival,)))
        departing = replace(rival, vel=(2200., 0., 0.))
        self.assertIsNotNone(choices(replace(f, others=(departing,)))[1].target("small_pads"))
        for changed in (replace(f, pads=()), replace(f, pads=((0., -2816., False, 4.),)),
                        replace(f, kickoff=True), replace(f, touched=True),
                        replace(f, ball=(0., -3350., 93.)),
                        replace(f, ball=(0., -1000., 93.), velocity=(0., -2400., 0.)),
                        replace(f, me=replace(f.me, grounded=False))):
            self.no_route(changed)

    def test_fast_direct_run_already_crosses_a_pad(self):
        f = approach()
        yaw = pi/2+.15
        me = replace(f.me, yaw=yaw, vel=(1300.*cos(yaw), 1300.*sin(yaw), 0.))
        # The second pad is on the direct line. Keep the long approach
        # rather than detouring laterally to the first one.
        f = replace(f, me=me, others=(replace(f.others[0], pos=(2600., 3990., 17.)),))
        self.assertIsNotNone(choices(f)[1].target("small_pads"))
        self.no_route(replace(f, pads=(*f.pads, (0., -1024., False, 0.))))

    def test_support_never_leaves_a_settled_lane_or_cuts_a_handoff_for_boost(self):
        f = approach()
        mate = replace(f.me, id=2, pos=(0., -240., 17.), vel=(0., 0., 0.))
        f = replace(f, others=(*f.others, mate), ball=(0., 0., 93.))
        role = Rotation().observe(f, False, Counter())[0][f.me.id]
        self.assertEqual(role.rank, 1)
        self.assertIsNotNone(choices(f, assignment=role)[1].target("small_pads"))
        self.no_route(f, replace(role, yielding=True))
        self.no_route(f, replace(role, danger=True))
        waiting = replace(f.me, pos=(-630., -1720., 17.), vel=(0., 0., 0.))
        self.no_route(replace(f, me=waiting, pads=((-630., -1430., False, 0.),)), role)
