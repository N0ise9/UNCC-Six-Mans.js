"""Native replay tests for the anticipation head. No simulator required."""
from unittest import TestCase

import torch

import league_intent as intent


def timeline(size=2, n=130, hz=20):
    rows = torch.zeros(n, 16+42*size)
    rows[:, 0] = torch.arange(n)/hz
    rows[:, 1] = size
    rows[:, 3] = 300.-rows[:, 0]
    rows[:, 9] = 93.
    cars = rows[:, 16:].reshape(n, 2*size, 21)
    cars[..., 0] = 1800.+torch.arange(2*size)*300.
    cars[..., 2] = 17.
    cars[..., 9] = 1.
    actions = torch.zeros(n, 2*size, 8)
    return rows, actions, cars


def tactics(y, seat=0):
    groups = y[0, seat, intent.COMMANDS:].reshape(2, len(intent.EVENTS))
    return dict(zip(intent.EVENTS, groups.T, strict=True))


def carry(height, tick=6):
    f, a, c = timeline(3)
    f[:, 9] = height+138.
    f[tick:, 11] = 900.
    f[:, 8] = (f[:, 0]-f[tick, 0]).relu()*900.
    c[:, 0, 0] = 0.
    c[:, 0, 1] = f[:, 8]-35.
    c[:, 0, 2] = height
    c[:, 0, 4] = 900.
    c[:, 1, 0:2] = torch.tensor([500., -1000.])
    return f, a, c


class Intent(TestCase):
    def test_simulated_commands_match_replay_edges_at_30_hz(self):
        f, a, _ = timeline(n=94, hz=30)
        clip = a[:, 0]
        clip[3:4, 5] = 1.    # A one-frame jump exactly at 100 ms.
        clip[8:30, 6] = 1.   # First packet after 250 ms.
        clip[:7, 7] = 1.     # Release before 250 ms.
        clip[15:90, 7] = 1.
        labels = intent.simulated_commands(clip, 30)
        replay = intent.targets(f, a)[:, 0, :intent.COMMANDS]
        torch.testing.assert_close(labels, replay, equal_nan=True)
        command = labels.reshape(len(clip), len(intent.HORIZONS), 6)
        self.assertEqual(command[0, :, 0].tolist(), [1, 1, 1, 1, 1])
        self.assertEqual(command[0, :, 1].tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(command[0, :, 5].tolist(), [0, 1, 1, 1, 1])
        self.assertTrue(command[0, :, [2, 3, 4]].isnan().all())
        self.assertEqual(command[3, 0, 3], 1.)

    def test_simulated_commands_require_full_coverage_inside_each_clip(self):
        clip = torch.zeros(91, 8)
        clip[1:, 5] = 1.
        clip[:1, 6] = 1.
        for i, ticks in enumerate((3, 8, 15, 30, 90)):
            with self.subTest(horizon=intent.HORIZONS[i]):
                # Even observed edges are withheld if the clip ends early.
                early = intent.simulated_commands(clip[:ticks], 30)
                self.assertTrue(early[:, 6*i:].isnan().all())
                labels = intent.simulated_commands(clip[:ticks+1], 30)
                group = labels[:, 6*i:6*i+6]
                self.assertEqual(group[0, [0, 4, 2]].tolist(), [1, 1, 0])
                self.assertTrue(group[1:].isnan().all())
                self.assertTrue(labels[:, 6*i+6:].isnan().all())
        for n in (0, 1):
            labels = intent.simulated_commands(clip[:n], 30)
            self.assertEqual(labels.shape, (n, intent.COMMANDS))
            self.assertTrue(labels.isnan().all())

    def test_button_edges_are_timed_not_held_or_backfilled(self):
        for hz in (20, 40):
            f, a, _ = timeline(hz=hz)
            a[1:hz//5, 0, 5] = 1.
            a[hz//10+1:, 0, 6] = 1.
            a[:hz//4+1, 0, 7] = 1.
            y = intent.targets(f, a)
            self.assertEqual(y.shape, (len(f), 4, 48))
            command = y[:, 0, :30].reshape(len(f), 5, 6)
            self.assertEqual(command[0, :, 0].tolist(), [1]*5)
            self.assertEqual(command[0, :, 1].tolist(), [0, 1, 1, 1, 1])
            self.assertEqual(command[0, :, 5].tolist(), [0, 0, 1, 1, 1])
            self.assertTrue(command[1, :, 0].isnan().all())
            self.assertEqual(command[1, :, 3].tolist(), [0, 1, 1, 1, 1])
            self.assertTrue(y[-1].isnan().all())

    def test_missing_commands_cannot_prove_absence_of_an_edge(self):
        f, a, _ = timeline()
        a[..., :5] = torch.nan
        a[2, 0, 5:7] = torch.nan
        a[3:, 0, 6] = 1.
        y = intent.targets(f, a)
        self.assertTrue(y[0, 0, :2].isnan().all())
        self.assertTrue(y[0, 0, 6].isnan())
        self.assertEqual(y[0, 0, 7], 1.)
        self.assertTrue(y[2, 0, :30].reshape(5, 6)[:, [0, 1, 3, 4]].isnan().all())
        self.assertEqual(tactics(y)["grounded"].tolist(), [1., 1.])
        f[52, 7] = torch.nan
        self.assertTrue(intent.targets(f, a)[0, :, -9:].isnan().all())

    def test_no_rejoin_across_reset_score_kickoff_or_missing_time(self):
        for channel in (0, 2, 4, 5, 6):
            f, a, _ = timeline()
            f[8, channel] += 1.
            a[9:, :, 5] = 1.
            y = intent.targets(f, a)
            self.assertEqual(y[0, 0, 6], 0.)
            self.assertTrue(y[0, :, 12:].isnan().all())
            self.assertEqual(y[9, 0, 3], 0.)
            self.assertEqual(y[9, 0, -6], 1.)

    def test_evidence_does_not_extend_past_a_deadline_or_the_available_part(self):
        f, a, _ = carry(250., tick=37)
        full = intent.targets(f, a)
        events = tactics(full)
        # Touch at 1.85 seconds, carry verified at 2.10 seconds.
        self.assertEqual(events["aerialTouch"].tolist(), [1., 1.])
        self.assertEqual(events["aerialCarry"].tolist(), [0., 1.])
        short = intent.targets(f[:41], a[:41])
        self.assertTrue(short[0, :, 24:30].isnan().all())
        self.assertTrue(short[0, :, -9:].isnan().all())
        torch.testing.assert_close(short[0, :, 30:39], full[0, :, 30:39], equal_nan=True)
        for n in (0, 1):
            empty = intent.targets(f[:n], a[:n])
            self.assertEqual(empty.shape, (n, 6, intent.WIDTH))
            self.assertTrue(empty.isnan().all())

    def test_carrier_support_and_opponent_evidence_mirror_both_teams(self):
        for height, kind in ((17., "groundCarry"), (250., "aerialCarry")):
            f, a, cars = carry(height)
            a.fill_(torch.nan)
            y = intent.targets(f, a)
            self.assertTrue(y[..., :30].isnan().all())
            self.assertEqual(tactics(y)[kind].tolist(), [1., 1.])
            self.assertEqual(tactics(y)["grounded"].tolist(), [float(height == 17.)]*2)
            self.assertEqual(tactics(y)["advance"].tolist(), [1., 1.])
            self.assertEqual(tactics(y)["support"].tolist(), [0., 0.])
            self.assertEqual(tactics(y, 1)["support"].tolist(), [1., 1.])
            self.assertEqual(tactics(y, 3)["rivalAdvance"].tolist(), [1., 1.])
            swap = [5, 3, 4, 2, 0, 1]
            cars.copy_(cars[:, swap])
            cars[..., [0, 1, 3, 4]] *= -1.
            f[:, [7, 8, 10, 11]] *= -1.
            torch.testing.assert_close(intent.targets(f, a), y[:, swap], equal_nan=True)

    def test_contest_requires_both_cars_approaching_and_an_impulse(self):
        f, a, c = timeline(1)
        c[..., 0] = torch.tensor([-170., 170.])
        c[..., 3] = torch.tensor([900., -900.])
        self.assertFalse(tactics(intent.targets(f, a))["contest"].any())
        f[5:, 11] = 700.
        y = intent.targets(f, a)
        for seat in (0, 1):
            e = tactics(y, seat)
            self.assertEqual(e["contest"].tolist(), [1., 1.])
            self.assertTrue(e["support"].isnan().all())
            self.assertTrue(e["advance"].isnan().all())
        c[:, 1, 3] = 900.
        self.assertFalse(tactics(intent.targets(f, a))["contest"].any())

    def test_recovery_requires_car_motion_not_only_a_ball_rolling_past(self):
        f, a, c = timeline()
        c[:, :2, 1] = 600.
        f[:, 8] = 650.*f[:, 0]
        c[:, 1, 1] -= 450.*f[:, 0]
        y = intent.targets(f, a)
        self.assertEqual(tactics(y)["recover"].tolist(), [0., 0.])
        self.assertEqual(tactics(y, 1)["recover"].tolist(), [1., 1.])

    def test_metrics_only_count_idle_jump_and_boost_and_masks_have_zero_gradient(self):
        f, a, _ = timeline()
        a[4:, 0, 5] = 1.
        a[1:, 0, 7] = 1.
        a[:, 1, 5:7] = 1.
        labels = intent.targets(f, a)[0, :2]
        pred = torch.zeros_like(labels, requires_grad=True)
        stats = intent.metrics(pred, labels)
        self.assertEqual(stats.shape, (5, 3))
        self.assertEqual(stats[:, 0].tolist(), [2.]*5)
        self.assertEqual(stats[:, 1].tolist(), [.5]*5)
        self.assertEqual(stats[:, 2].tolist(), [0., 1., 1., 1., 1.])
        labels[1] = torch.nan
        loss = intent.objective(pred, labels)
        self.assertEqual(loss.shape, (2,))
        self.assertEqual(loss[1], 0.)
        self.assertTrue(loss.isfinite().all())
        loss.sum().backward()
        self.assertTrue(pred.grad.isfinite().all())
        self.assertTrue(pred.grad[labels.isfinite()].abs().gt(0).all())
        self.assertFalse(pred.grad[labels.isnan()].any())
