"""Per-event attribution in persistent GPU practice, with scripted CPU fields."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from league_metrics import KEYS, Metrics


class Field:
    def __init__(self, size=1):
        self.n, self.c = 1, size*2
        self.cars = torch.zeros(1, self.c, 19)
        self.cars[0, :, 0] = 800.
        self.cars[0, :, 2] = 17.
        self.cars[0, :, 14:17] = 1.
        self.ball = torch.zeros(1, 9)
        self.ball[0, 2] = 93.
        self.scores = torch.zeros(1, 2)
        self.touched = torch.zeros(1, self.c)
        self.cmd = torch.zeros(1, self.c, 8)
        self.tracker = Metrics(self)

    def step(self, hits=(), kickoff=False, lane=None, goal=None, held=None, restart=False):
        def side(index):
            return torch.tensor([[index == 0, index == 1]])
        self.touched.zero_()
        for j in hits:
            self.touched[0, j] = 1.
        row = self.tracker.step(self, self.cmd, side(goal).float(),
            torch.tensor([restart or goal is not None]), torch.tensor([kickoff]), side(held), side(lane))
        return tuple(dict(zip(KEYS, data.tolist(), strict=True)) for data in row[0])


class LeagueMetrics(TestCase):
    def test_contacts_control_and_no_aliases(self):
        f = Field(3)
        blue, orange = f.step((0, 2, 4), held=1)
        self.assertEqual((blue["ticks"], blue["touches"], orange["touches"]), (1, 2, 1))
        self.assertEqual((blue["possessionTicks"], orange["possessionTicks"]), (0, 1))
        self.assertEqual(f.step()[0]["touches"], 0)
        self.assertEqual(f.touched.sum(), 0)

    def test_contest_requires_pressure_and_waits_for_outcome(self):
        f = Field()
        f.step((0,))
        for _ in range(10):
            self.assertEqual(f.step()[0]["challenges"], 0)
        f.cars[0, :, 0] = 300.
        f.step((0, 1))
        for _ in range(8):
            self.assertEqual(f.step((0,))[0]["challenges"], 0)
        f.ball[0, 1] = 600.
        blue, orange = f.step(held=1)
        # Keeping possession can matter more than which half the ball is in.
        self.assertEqual((blue["challenges"], orange["challenges"]), (1, 1))
        self.assertEqual((blue["challengeWins"], orange["challengeWins"]), (0, 1))
        self.assertEqual(f.step()[0]["challenges"], 0)

    def test_kickoff_is_separate_from_open_play_and_stalls_only_once(self):
        f = Field()
        f.cars[0, :, 0] = 100.
        f.step((0, 1), kickoff=True)
        for _ in range(17):
            self.assertEqual(f.step()[0]["kickoffs"], 0)
        f.ball[0, 1] = -550.
        blue, orange = f.step()
        self.assertEqual((blue["kickoffs"], blue["kickoffWins"], blue["challenges"]), (1, 0, 0))
        self.assertEqual((orange["kickoffs"], orange["kickoffWins"]), (1, 1))
        f.step(restart=True)
        self.assertEqual(sum(f.step(kickoff=True)[0]["kickoffs"] for _ in range(100)), 1)
        f.step((0,), kickoff=True)
        self.assertEqual(sum(f.step()[0]["kickoffs"] for _ in range(20)), 0)

    def test_an_early_goal_decides_the_opening_once(self):
        f = Field()
        f.step((0,), kickoff=True)
        blue, orange = f.step(lane=1, held=1, goal=0)
        self.assertEqual((blue["kickoffWins"], orange["kickoffWins"]), (1, 0))
        self.assertEqual(sum(f.step()[0]["kickoffs"] for _ in range(24)), 0)

    def test_shots_need_a_clean_new_lane_and_goals_need_uninterrupted_flight(self):
        f = Field(2)
        self.assertEqual(f.step((0,), lane=0)[0]["shots"], 0)
        for _ in range(20):
            f.step(lane=0)
        blue, orange = f.step(goal=0, lane=0)
        self.assertEqual((blue["shots"], blue["conversions"], orange["threats"]), (1, 1, 1))
        f.step((0,), lane=0)
        blue, _ = f.step((1,), lane=0)
        self.assertEqual((blue["shots"], blue["conversions"]), (1, 0))
        self.assertEqual(f.step(goal=0, lane=0)[0]["conversions"], 0)
        for hits in ((0, 2), (0, 1), (2,), ()):
            f.step(hits, lane=0)
            self.assertEqual(f.step(goal=0, lane=0)[0]["shots"], 0)
        # A kickoff or a later goal cannot convert an old shot.
        f.step((0,), lane=0)
        self.assertEqual(sum(f.step()[0]["shots"] for _ in range(45)), 1)
        self.assertEqual(f.step(goal=0)[0]["conversions"], 0)
        blue, _ = f.step((0,), goal=0)
        self.assertEqual((blue["shots"], blue["conversions"]), (1, 1))

    def test_defensive_interventions_need_a_touch_and_sustained_safety(self):
        f = Field()
        f.step(lane=1)
        blue, _ = f.step()
        self.assertEqual((blue["threats"], blue["interventions"]), (1, 0))
        f.step(lane=1)
        f.step((0,))
        blue, _ = f.step(lane=1)
        self.assertEqual((blue["threats"], blue["interventions"]), (1, 0))
        f.step((0,))
        for _ in range(2):
            self.assertEqual(f.step()[0]["interventions"], 0)
        blue, _ = f.step()
        self.assertEqual((blue["threats"], blue["interventions"]), (1, 1))
        self.assertEqual(f.step()[0]["interventions"], 0)
        f.step(lane=1)
        f.step((0,))
        self.assertEqual(f.step(goal=1)[0]["interventions"], 0)

    def test_boost_requires_fuel_and_speed_gain(self):
        f = Field(2)
        f.cmd[0, :, 6] = 1.
        f.cars[0, :, 3] = torch.tensor([40., 20., 15., 100.])
        f.cars[0, 3, 18] = 1.
        f.cars[0, 0, 15] = 0.
        blue, orange = f.step()
        self.assertEqual((blue["boostTicks"], blue["usefulBoostTicks"]), (2, 1))
        self.assertEqual((orange["boostTicks"], orange["usefulBoostTicks"]), (1, 0))
        f.cars[0, 0, 3] = 200.
        blue, _ = f.step()
        self.assertEqual((blue["boostTicks"], blue["usefulBoostTicks"]), (1, 0))

    def test_native_burn_includes_midpoint_refill_and_ignores_dry_or_ineffective_requests(self):
        f = Field(2)
        f.events = torch.zeros(1, f.c, 7)
        f.cars[0, 0, 15] = 0.
        f.tracker.reset()
        f.cmd[0, 1, 6] = 1.
        f.events[0, :, 6] = torch.tensor([1., 0., 1., 1.])
        f.cars[0, 0, 15] = 11.
        f.cars[0, :, 3] = torch.tensor([40., 80., 15., 70.])
        f.cars[0, 3, 18] = 1.
        blue, orange = f.step()
        self.assertEqual((blue["boostTicks"], blue["usefulBoostTicks"]), (1, 1))
        self.assertEqual((orange["boostTicks"], orange["usefulBoostTicks"]), (1, 0))
        f.events.zero_()
        self.assertEqual(f.step()[0]["boostTicks"], 0)

    def test_aerial_credit_belongs_to_the_launching_car(self):
        f = Field(2)
        f.cars[0, :, 16] = 0.
        f.cmd[0, 0, 5] = 1.
        f.step()
        f.ball[0, 2] = 500.
        f.cars[0, :, 2] = 400.
        self.assertEqual(f.step((1,))[0]["aerialHits"], 0)
        blue, _ = f.step((0,))
        self.assertEqual((blue["aerials"], blue["aerialHits"]), (1, 1))
        self.assertEqual(f.step((0,))[0]["aerialHits"], 0)
        f.cars[0, :, 16] = 1.
        f.cars[0, :, 2] = 17.
        f.step()
        f.cars[0, :, 16] = 0.
        f.step()
        f.cars[0, :, 2] = 400.
        f.step()
        f.cars[0, :, 16] = 1.
        f.cars[0, :, 2] = 17.
        blue, _ = f.step()
        self.assertEqual((blue["aerials"], blue["aerialHits"]), (1, 0))

    def test_recovery_clock_starts_on_final_descent_and_times_out_once(self):
        f = Field()
        f.cars[0, :, 16] = 0.
        f.cars[0, :, 2] = 400.
        for _ in range(20):
            self.assertEqual(f.step()[0]["recoveries"], 0)
        f.cars[0, :, 2] = 95.
        f.cars[0, :, 5] = -400.
        for _ in range(6):
            self.assertEqual(f.step()[0]["recoveries"], 0)
        f.cars[0, :, 2] = 17.
        f.cars[0, :, 16] = 1.
        f.cars[0, 1, 14] = -1.
        blue, orange = f.step()
        self.assertEqual((blue["recoveries"], blue["quickRecoveries"]), (1, 1))
        self.assertEqual((orange["recoveries"], orange["quickRecoveries"]), (1, 0))
        f.cars[0, 1, 14] = 1.
        self.assertEqual(f.step()[1]["recoveries"], 0)

    def test_demo_restart_and_warmup_cannot_supply_phantom_success(self):
        for interruption in ("demo", "restart", "warmup"):
            f = Field()
            f.cmd[0, 0, 5] = 1.
            f.cars[0, 0, 16] = 0.
            f.step()
            f.ball[0, 2] = 490.
            f.cars[0, 0, 2] = 400.
            if interruption == "demo":
                f.cars[0, 0, 18] = 1.
            f.step(restart=interruption == "restart")
            if interruption == "warmup":
                f.tracker.reset()
            f.cars[0, 0, 18] = 0.
            self.assertEqual(f.step((0,))[0]["aerialHits"], 0)

    def test_independent_fields_and_team_sizes_with_bounded_counts(self):
        for size in (1, 2, 3):
            cars = torch.zeros(4, size*2, 19)
            f = SimpleNamespace(n=4, c=size*2, cars=cars, ball=torch.zeros(4, 9),
                                touched=torch.zeros(4, size*2), scores=torch.zeros(4, 2))
            cmd, empty = torch.zeros(4, size*2, 8), f.scores.bool()
            tracker = Metrics(f)
            f.touched[1, size] = 1.
            tracker.step(f, cmd, f.scores, empty[:, 0], empty[:, 0], empty, empty)
            f.touched.zero_()
            f.ball[:, 1] = -700.
            for _ in range(9):
                row = tracker.step(f, cmd, f.scores, empty[:, 0], empty[:, 0], empty, empty)
            self.assertEqual(row.shape, (4, 2, len(KEYS)))
            self.assertEqual(row.dtype, torch.float32)
            self.assertEqual(row[:, 1, KEYS.index("challengeWins")].tolist(), [0., 1., 0., 0.])
            self.assertTrue((row[..., 4::2] <= row[..., 3::2]).all())
