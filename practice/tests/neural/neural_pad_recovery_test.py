"""Match-only support routes, priority rules and verified pickup credit."""
from dataclasses import replace
from math import pi
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arena import Controls
from neural_coordination import recovered_pad, recovery_pad
from neural_play import Arena
from neural_trials import _car
from simulation import rs


def rotation(size=2, team=0, focus=True):
    """The supporting car will just miss a midfield pad unless it steers."""
    d = 1 - 2 * team
    field = Arena(size, Random(13), "matches")
    field.reset(dict(live={}, prior={}, replays={}, timing={}), [], [], {"match_focus": focus})
    field.team = field.slot = team
    sim = field.sim
    sim._begin(False)
    sim._arena.ball.set_state(rs.BallState(pos=rs.Vec(1710*d, -640*d, 93)))
    sim._cars[team].set_state(_car(1710*d, -1270*d, 17, d*pi/2, 0, 40))
    sim._cars[team+2].set_state(_car(160*d, -400*d, 17, -d*pi/2, 1050, 5))
    if size == 3:
        sim._cars[team+4].set_state(_car(-1650*d, 530*d, 17, -d*pi/2, 0, 40))
    for i, car in enumerate(sim._cars[1-team::2]):
        car.set_state(_car(d*(1900*i-1900), d*3600, 17, -d*pi/2, 0, 40))
    sim._observe()
    field.new_play()
    field.rivals = lambda frames, first: [Controls()] * size
    return field


def attempt(field, turn=True):
    total = 0.
    for tick in range(9):
        commands = [Controls()] * field.size
        commands[1] = Controls(throttle=1., steer=-1. if turn and tick < 2 else 0.)
        rewards, _, labels = field.act_team(commands)
        if not tick:
            first = labels
        total += rewards[1]
    return first, total


class PadRecoveryTests(TestCase):
    def test_mirrored_steering_only_and_native_small_pad_pickup(self):
        for size in (2, 3):
            for team in (0, 1):
                with self.subTest(size=size, team=team):
                    field, legacy = rotation(size, team), rotation(size, team, False)
                    targets, reward = attempt(field)
                    original, baseline = attempt(legacy)
                    self.assertEqual(targets[1][1], 0)
                    self.assertNotEqual(original[1][1], 0)
                    original[1][1] = targets[1][1]
                    self.assertEqual(targets, original)
                    self.assertEqual(field.learners[1].frame.me.boost, 17)
                    self.assertAlmostEqual(reward - baseline, .018)
                    self.assertGreater(field.stats[f"pad_{size}_guided"], 0)
                    self.assertEqual(field.stats[f"pad_{size}_recovered"], 1)
                    self.assertFalse(any(k.startswith("pad_") for k in legacy.stats))

    def test_no_payout_for_miss_or_repeat_pickup(self):
        for turn in (False, True):
            field = rotation()
            field.learners[1].recovered = turn  # Already credited earlier in this play.
            _, reward = attempt(field, turn)
            _, baseline = attempt(rotation(focus=False), turn)
            self.assertAlmostEqual(reward, baseline)
            self.assertEqual(field.stats["pad_2_recovered"], 0)
            self.assertEqual(field.learners[1].frame.me.boost, 17 if turn else 5)
            field.new_play()
            self.assertFalse(field.learners[1].recovered)

    def test_no_teacher_override_for_first_player_outlet_or_protection(self):
        for reason in ("first", "outlet", "protection"):
            field = rotation()
            seat = field.learners[1]
            if reason == "first":
                seat.role = "first"
            if reason == "protection":
                seat.lane = (0., -3300., 0.)
            self.assertIsNotNone(recovery_pad(seat.frame, seat.lane))
            run = {"steer": 1.} if reason == "outlet" else None
            with patch("neural_sequences.outlet_run", return_value=run):
                targets = field._targets([s.frame for s in field.learners], [s.role for s in field.learners])
            if run:
                self.assertEqual(targets[1][1], 2)
            self.assertIsNone(seat.pad_route)
            self.assertEqual(field.stats["pad_2_guided"], 0)

    def test_no_detours_for_danger_traffic_or_bad_pad(self):
        seat = rotation().learners[1]
        frame, lane = seat.frame, seat.lane
        self.assertEqual(recovery_pad(frame, lane)[0], (0., -1024.))
        crossing = replace(frame.others[0], pos=(0., -1670., 17.), vel=(0., 1050., 0.))
        for change in (dict(kickoff=True), dict(me=replace(frame.me, grounded=False)),
                       dict(me=replace(frame.me, boost=24)), dict(me=replace(frame.me, demolished=True)),
                       dict(me=replace(frame.me, yaw=pi/2)), dict(me=replace(frame.me, vel=(0, 950, 0))),
                       dict(ball=(0, -2200, 93)), dict(velocity=(0, -1500, 0)),
                       dict(ball=(0, -1600, 93)), dict(others=(crossing,)),
                       dict(pads=()), dict(pads=((0, -1024, True, 0),)),
                       dict(pads=((0, -1024, False, 1), (0, -1100, False, 0))),
                       dict(pads=((-240, -1024, False, 0),))):
            self.assertIsNone(recovery_pad(replace(frame, **change), lane), change)

    def test_cooldown_refill_and_lane_progress_must_agree(self):
        seat = rotation().learners[1]
        before = replace(seat.frame, me=replace(seat.frame.me, pos=(0., -840., 17.)))
        pad, _ = recovery_pad(before, seat.lane)
        after = replace(before, me=replace(before.me, pos=(0., -920., 17.), boost=17.),
                        pads=((0., -1024., False, 3.95),))
        self.assertTrue(recovered_pad(before, after, pad, seat.lane))
        for change in (dict(pads=before.pads), dict(pads=((0., 1024., False, 3.95),)),
                       dict(me=replace(after.me, boost=5)), dict(me=replace(after.me, boost=100)),
                       dict(me=replace(after.me, pos=before.me.pos)),
                       dict(me=replace(after.me, pos=(0., -1500., 17.)))):
            self.assertFalse(recovered_pad(before, replace(after, **change), pad, seat.lane))
