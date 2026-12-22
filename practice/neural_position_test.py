"""Visible match geometry must agree with the causes of a driving lesson."""
from dataclasses import asdict, replace
from math import atan2, dist, hypot, pi
from random import Random
from unittest import TestCase

import numpy as np

from arena import Car, Controls, Frame
from neural_coordination import rotate_to, support_lane
from neural_features import History, POSITION, V4_WIDTH, V5_WIDTH, V6_WIDTH, V7_WIDTH, WIDTH, labels, observe
from neural_intercept import intercepts
from neural_play import Arena, _Seat, rotation
from neural_races import free_intercept, read


def crossing(team=0):
    """The player farther from the ball is already in its path."""
    d = 1 - 2*team
    lead = Car(1, team, (1400*d, -650*d, 17), (0, 850*d, 0), d*pi/2, 50.)
    mate = replace(lead, id=2, pos=(0, -740*d, 17), vel=(0, 700*d, 0))
    rival = Car(3, 1-team, (-1700*d, 2300*d, 17), (0, 0, 0), -d*pi/2, 50.)
    rivals = rival, replace(rival, id=4, pos=(0, 4000*d, 17))
    return [Frame(0., car, (other, *rivals), (0., 0., 93.), (1800*d, 0., 0.))
            for car, other in ((lead, mate), (mate, lead))]


class PositionTests(TestCase):
    def test_moving_ball_corrects_conflicting_teacher_only_for_the_challenger(self):
        for team in (0, 1):
            frames = crossing(team)
            first, last = frames
            self.assertGreater(dist(first.me.pos, first.ball), dist(last.me.pos, last.ball))
            roles = rotation(frames)
            self.assertEqual(roles, ["first", "last"])
            self.assertEqual(free_intercept(first), dict(throttle=1., steer=1., handbrake=False))
            self.assertIsNone(free_intercept(last))

            field = Arena(2, Random(43), "matches")
            field.reset({"live": {}, "prior": {}, "replays": {}, "timing": {}}, [], [], {"transfer": True})
            field.learners = [_Seat(team+2*i, frame, roles[i]) for i, frame in enumerate(frames)]
            attack, cover = field._targets(frames, roles)
            # Exercise the real scripted teacher and the full set of match priorities.
            self.assertEqual(field.teacher.drivers[first.me.id].action, "support")
            self.assertEqual(attack, [2, 2, -1, -1, -1, -1, -1, 0])
            self.assertEqual(cover, labels(asdict(rotate_to(last, support_lane(last, "last")))))
            self.assertEqual(field.stats["position_reads"], 1)
            self.assertEqual(field.stats["position_redirects"], 1)

    def test_narrow_wins_are_not_free_intercepts(self):
        f, _ = crossing()
        for i, y in ((0, -1020), (1, 750)):
            others = list(f.others)
            others[i] = replace(others[i], pos=(1600, y, 17))
            tight = replace(f, others=tuple(others))
            self.assertIsNotNone(read(tight))
            self.assertIsNone(free_intercept(tight))
        for changed in (replace(f, kickoff=True), replace(f, touched=True),
                        replace(f, me=replace(f.me, grounded=False)), replace(f, ball=(0, 0, 900))):
            self.assertIsNone(free_intercept(changed))

    def test_carrier_beats_a_cutting_teammate_and_roles_collapse_after_demolition(self):
        carrier = Car(1, 0, (0, -200, 17), (0, 600, 0), pi/2, 35.)
        cutter = replace(carrier, id=2, pos=(100, -50, 17), vel=(0, 1800, 0))
        cover = replace(carrier, id=3, pos=(-400, -3100, 17))
        for down in (False, True):
            cars = replace(carrier, demolished=down), cutter, cover
            frames = [Frame(0., me, tuple(c for c in cars if c != me), (0, 0, 93), (0, 600, 0))
                      for me in cars]
            self.assertEqual(rotation(frames), [None, "first", "last"] if down else ["first", "second", "last"])
            cues = np.stack([observe(f)[POSITION] for f in frames])
            if down:
                self.assertFalse(cues[0].any())
                np.testing.assert_array_equal(cues[1:, :3], np.eye(3)[[0, 2]])
            else:
                self.assertLess(cues[0, 4], 0.)  # cutter's raw ETA is shorter
                np.testing.assert_array_equal(cues[:, :3], np.eye(3))

    def test_private_touch_on_a_stationary_ball_cannot_create_two_challengers(self):
        stopped = Car(8, 0, (0, -208, 17), (0, 0, 0), pi/2, 35.)
        close = replace(stopped, id=2, pos=(100, 0, 17), vel=(0, 1300, 0))
        frames = [Frame(0., me, (mate,), (0, 0, 93), (0, 0, 0), touched=me == stopped)
                  for me, mate in ((stopped, close), (close, stopped))]
        self.assertEqual(rotation(frames), ["last", "first"])
        np.testing.assert_array_equal([observe(f)[POSITION][:3] for f in frames], np.eye(3)[[2, 0]])

    def test_intercept_angles_are_car_relative_and_allow_for_ongoing_turns(self):
        for blue, orange in zip(crossing(), crossing(1)):
            cues = observe(blue)[POSITION]
            np.testing.assert_allclose(cues, observe(orange)[POSITION], atol=1e-6)
            self.assertTrue(np.isfinite(cues).all())
            self.assertLessEqual(np.abs(cues).max(), 1.)
        f, _ = crossing()
        me = replace(f.me, pos=(0, -1600, 17))
        f = replace(f, me=me, ball=(140, 0, 93), velocity=(0, 0, 0), others=())
        angle = -atan2(140, 1600)
        gap = hypot(140, 1600)
        np.testing.assert_allclose(observe(f)[POSITION][8:14],
                                   [1600/gap, -140/gap, angle*5, gap/3200,
                                    850*1600/gap/2300, .076], atol=1e-6)
        turning = replace(me, angular=(0, 0, angle/.095))
        self.assertAlmostEqual(observe(replace(f, me=turning))[POSITION][10], 0., places=6)

    def test_guard_route_replaces_normal_support_when_a_rival_is_about_to_shoot(self):
        f, _ = crossing()
        back = replace(f.me, pos=(0, -3300, 17), vel=(0, 500, 0))
        mate = replace(f.others[0], pos=(620, -1300, 17))
        rival = replace(f.others[1], pos=(0, -600, 17), vel=(0, -1450, 0))
        frame = replace(f, me=back, others=(mate, rival), ball=(0, -950, 93), velocity=(0, 0, 0))
        guarding = observe(frame)[POSITION]
        self.assertEqual(guarding[2], 1.)
        self.assertEqual(guarding[19], 1.)
        self.assertLess(guarding[14], 0.)  # return toward goal
        self.assertLess(guarding[18], 0.)  # moving away from the cover point
        self.assertFalse(observe(replace(frame, others=(mate,)))[POSITION][19])

    def test_pad_costs_follow_the_assigned_route_and_nearest_pad_cooldown(self):
        for i, frame in enumerate(crossing()):
            start = frame.me.pos[:2]
            end = (support_lane(frame, "last") if i else intercepts(frame)[frame.me.id].point)[:2]
            inline = tuple((a+b)/2 for a, b in zip(start, end))
            wide = start[0] + 500, start[1]
            pads = ((3500, 3600, False, 0.), (*inline, False, 3.), (*wide, True, 0.))
            cues = observe(replace(frame, pads=pads))[POSITION]
            extra = 500 + dist(wide, end) - dist(start, end)
            np.testing.assert_allclose(cues[23:26], [dist(start, inline)/3200, 0., 0.], atol=1e-6)
            np.testing.assert_allclose(cues[29:32], [500/3200, min(1., extra/1100), 1.], atol=1e-6)
            self.assertFalse(observe(frame)[POSITION][20:].any())

    def test_position_independent_of_drill_cues_and_history(self):
        f, _ = crossing()
        self.assertEqual(POSITION, slice(V6_WIDTH, V7_WIDTH))
        self.assertEqual(V7_WIDTH - V6_WIDTH, 32)
        expected = observe(f)[POSITION]
        for objective in (None, "ground_dribble", "save"):
            history = History(objective)
            history.observe(replace(f, time=-1/15))
            row = history.observe(f, Controls(steer=-1., boost=True))
            self.assertEqual(row[V4_WIDTH:V5_WIDTH].sum(), 2 if objective else 0)
            np.testing.assert_array_equal(row[POSITION], expected)
        self.assertFalse(observe(replace(f, kickoff=True))[POSITION].any())
