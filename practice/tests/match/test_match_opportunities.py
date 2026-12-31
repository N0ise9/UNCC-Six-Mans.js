"""First-car decisions on both sides, using only pre-contact observations."""
from collections import Counter
from dataclasses import replace
from math import pi
from unittest import TestCase

from arena import Car, Frame
from match_attack import STRIKE, opportunity
from match_choices import choices, recorded_choice
from match_policy import BASE_WIDTH, INDEX, N
from match_rotation import Rotation


def incoming(size, d):
    team = int(d < 0)
    me = Car(0, team, (0, d*500, 17), (0, d*1200, 0), d*pi/2, 75.)
    others = tuple(Car(i, team ^ (i % 2), (d*(i*1050-3000), d*(250*i-3400), 17),
                       (0, 0, 0), d*pi/2, 35.) for i in range(1, size*2))
    return Frame(1., me, others, (0, d*1800, 445), (-475*d, 0., -80.), flip_available=True)


def role(f):
    if len(f.others) > 1:
        return Rotation().observe(f, False, Counter())[0].get(f.me.id)


class SkillWindows(TestCase):
    def test_prepare_a_low_cross_in_every_mode_before_the_ball_drops(self):
        for size in (1, 2, 3):
            for d in (-1, 1):
                f = incoming(size, d)
                first = role(f)
                obs, decision, interval = choices(f, previous="pathing", assignment=first)
                self.assertEqual(opportunity(f, first), "low")
                self.assertGreater(f.ball[2], 330)
                self.assertLess(obs.point[2], 180)
                self.assertGreater(decision.features[1], 0.)
                self.assertIsNotNone(recorded_choice(f, None, "power_shot"))
                for key in STRIKE:
                    self.assertGreater(obs.bias[INDEX[key]], -100)
                    self.assertGreater(decision.bias[INDEX[key]], 0.)
                    self.assertIsNotNone(decision.target(key))
                if size == 3:
                    self.assertEqual(interval, 5)
                    support = replace(first, rank=1)
                    self.assertIsNone(opportunity(f, support))
                    cover = choices(f, assignment=support)[0]
                    self.assertTrue(all(cover.bias[INDEX[k]] < -100 for k in STRIKE))

    def test_lost_race_cancels_the_shot_without_forcing_a_challenge(self):
        for d in (-1, 1):
            f = incoming(3, d)
            rival = replace(f.others[0], pos=(0, d*2100, 17), vel=(0, -d*1200, 0), yaw=-d*pi/2)
            f = replace(f, others=(rival, *f.others[1:]), ball=(0, d*1800, 93), velocity=(0, 0, 0))
            first = role(f)
            self.assertEqual(opportunity(f, first), "beaten")
            obs = choices(f, previous="power_shot", assignment=first)[0]
            for key in STRIKE:
                self.assertLess(obs.bias[INDEX[key]], -100)
            self.assertGreater(obs.bias[INDEX["fake_challenge"]], -100)

    def test_aerial_training_labels_survive_the_high_contact_transition(self):
        for d in (1, -1):
            for size in (1, 2, 3):
                for z in (750, 850):
                    f = replace(incoming(size, d), ball=(0, d*1800, z), velocity=(0, 0, 0))
                    obs = choices(f, assignment=role(f))[0]
                    self.assertEqual(opportunity(f, role(f)), "lift")
                    self.assertEqual(obs.point[2] > 600, z == 850)
                    for key in ("fast_aerial", "aerial"):
                        self.assertIsNotNone(recorded_choice(f, None, key))
                    dry = replace(f, me=replace(f.me, boost=1.))
                    self.assertNotEqual(opportunity(dry, role(dry)), "lift")
                    self.assertIsNone(recorded_choice(dry, None, "aerial"))

    def test_existing_dribble_gets_continuity_only_with_space_and_a_covered_net(self):
        i = INDEX["ground_dribble"]
        for d in (-1, 1):
            for size in (1, 2, 3):
                f = incoming(size, d)
                car = replace(f.me, pos=(-200*d, 420*d, 17), vel=(0, 600*d, 0))
                rival = replace(f.others[0], pos=(-180*d, 2600*d, 17), vel=(0, -180*d, 0), yaw=-d*pi/2)
                f = replace(f, me=car, others=(rival, *f.others[1:]),
                            ball=(-200*d, 600*d, 142), velocity=(0, 360*d, 0))
                o, plan, _ = choices(f, previous="ground_dribble", assignment=role(f))
                self.assertLess(plan.features[1], 0)
                self.assertGreater(plan.features[7], 0)
                self.assertLess(o.state[BASE_WIDTH-N+i], .5)
                self.assertGreater(o.bias[INDEX["power_shot"]], -100)
                for pos in ((3300*d, -3000*d, 17), (-210*d, 880*d, 17)):
                    other = replace(f, others=(replace(rival, pos=pos), *f.others[1:]))
                    alt = choices(other, previous="ground_dribble", assignment=role(other))[0]
                    self.assertEqual(alt.state[BASE_WIDTH-N+i], 1.)
