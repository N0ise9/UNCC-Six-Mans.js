"""CPU checks for the open-play fuel counters from GPU league rollouts."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from league_fuel import DEMO, KEYS, usage


def wave(ticks=1, seats=1):
    shape = (ticks, seats)
    x = torch.zeros(*shape, DEMO+1)
    x[..., 10] = .33
    x[..., 11] = 1.
    return SimpleNamespace(
        x=x, mid_x=x.clone(), learner=torch.ones(shape, dtype=torch.bool),
        alive=torch.ones(shape, dtype=torch.bool), terminal=torch.zeros(shape, dtype=torch.bool),
        burn=torch.zeros(shape, dtype=torch.bool), pickup=torch.zeros(shape),
        boost_end=torch.full(shape, 33.), executed=torch.zeros(*shape, 8),
        mid_executed=torch.zeros(*shape, 8))


class Fuel(TestCase):
    def test_both_halves_use_their_own_tank_and_actual_command(self):
        b = wave(seats=4)
        # A held press that runs out, a dry press across a refill, a
        # dry tap and a minimum-duration burn after releasing the button.
        b.x[0, :, 10] = torch.tensor([.01, 0., 0., .12])
        b.mid_x[0, :, 10] = torch.tensor([0., .12, 0., .11])
        b.executed[0, :, 6] = torch.tensor([1., 1., 0., 0.])
        b.mid_executed[0, :, 6] = torch.tensor([1., 1., 1., 0.])
        b.burn[0] = torch.tensor([True, True, False, True])
        b.pickup[0, 1] = 12.
        summary = usage(b)
        self.assertEqual(summary, dict(decisions=4, empty=2, low=3, burns=3, capped=0,
            cappedBurns=0, pickups=1, dryPickups=1, dryFollowed=0, dryBurned=0,
            commands=8, requests=5, dryCommands=4, dryRequests=3))
        self.assertTrue(all(type(n) is int for n in summary.values()))

    def test_inactive_learner_and_demo_boundaries_exclude_both_halves(self):
        b = wave(seats=5)
        b.x[..., 10] = b.mid_x[..., 10] = 0.
        b.executed[..., 6] = b.mid_executed[..., 6] = 1.
        b.pickup.fill_(12.)
        b.burn.fill_(True)
        b.x[0, 0, 13] = 1.
        b.learner[0, 1] = False
        b.terminal[0, 2] = True
        b.alive[0, 3] = False
        b.x[0, 4, DEMO] = 1.
        self.assertEqual(usage(b), dict.fromkeys(KEYS, 0))

    def test_only_real_open_play_pickups_with_continuous_followup_enter_spending_rate(self):
        b = wave(ticks=3, seats=10)
        b.x[0, :9, 10] = 0.
        b.x[1, :, 10] = .12
        b.boost_end[0, :] = b.pickup[0, :] = 12.
        b.burn[0, 0] = True
        b.x[1, 0, 10], b.boost_end[0, 0] = .11, 11.
        b.burn[1, 1] = True
        b.burn[2, 2] = True   # Too late for the pickup at t=0.
        b.learner[1, 3] = False
        b.x[1, 4, 13] = 1.
        b.terminal[1, 5] = True
        b.x[1, 6, DEMO] = 1.
        b.alive[1, 7] = False
        b.x[1, 8, 10] = .33  # Unobserved respawn or recording cut.
        b.burn[0, 3:] = True
        # A refill at the rollout boundary has no follow-up even when
        # the car already burned fuel after crossing the pad.
        b.x[2, 0, 10] = 0.
        b.pickup[2, 0] = 100.
        b.burn[2, 0] = True
        row = usage(b)
        self.assertEqual((row["pickups"], row["dryPickups"]), (11, 10))
        self.assertEqual((row["dryFollowed"], row["dryBurned"]), (3, 2))

    def test_capped_counts_only_horizontal_speed_near_the_floor_on_wheels(self):
        b = wave(seats=6)
        b.x[0, :, 3] = torch.tensor([1., -1., 1., 1., .99, .0])
        b.x[0, 2, 11] = 0.
        b.x[0, 3, 2] = 1.
        b.x[0, 5, 5] = 1.
        b.burn[0, 1:] = True
        b.executed[..., 6] = 1.
        row = usage(b)
        self.assertEqual((row["capped"], row["cappedBurns"], row["burns"]), (2, 1, 5))
