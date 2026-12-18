"""Check curriculum coverage independently of policy weights and training data."""
from collections import Counter
from unittest import TestCase
from unittest.mock import Mock, patch

from neural_rollouts import Rollouts, curriculum, partition


class CurriculumTests(TestCase):
    lanes = ("fundamentals", "mechanics", "situations", "matches")

    def by_size(self, fields, workers):
        groups = partition(fields, workers)
        lanes = curriculum(groups)
        self.assertEqual(lanes, curriculum(groups))
        self.assertEqual(groups, partition(fields, workers))
        result = {size: [] for size in (1, 2, 3)}
        for group, row in zip(groups, lanes, strict=True):
            for size, lane in zip(group, row, strict=True):
                result[size].append(lane)
        return result

    def test_twelve_fields_have_all_four_lanes_in_each_mode(self):
        for workers in range(1, 13):
            with self.subTest(workers=workers):
                for row in self.by_size(12, workers).values():
                    self.assertCountEqual(row, self.lanes)

    def test_small_modes_stay_mixed_until_their_fourth_field(self):
        for fields in range(1, 12):
            for row in self.by_size(fields, min(fields, 4)).values():
                if len(row) < 4:
                    self.assertEqual(row, ["mixed"] * len(row))
                else:
                    self.assertCountEqual(row, self.lanes)

    def test_six_workers_keep_all_learning_seats_and_pair_team_fields_with_drills(self):
        groups = partition(12, 6)
        seats = 0
        for sizes, lanes in zip(groups, curriculum(groups), strict=True):
            self.assertEqual(sum(sizes), 4)
            team = [lane in ("situations", "matches") for lane in lanes]
            self.assertEqual(sum(team), 1)
            seats += sum(size if full else 1 for size, full in zip(sizes, team, strict=True))
        self.assertEqual(seats * 128, 2304)

    def test_extra_fields_keep_lane_counts_balanced_across_workers(self):
        for fields in range(13, 33):
            plan = self.by_size(fields, 4)
            self.assertEqual(plan, self.by_size(fields, 1))
            for row in plan.values():
                counts = Counter(row)
                self.assertCountEqual(counts, self.lanes)
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    @patch("neural_rollouts.multiprocessing.get_context")
    @patch("neural_rollouts.Arena")
    def test_local_and_remote_workers_receive_distinct_assignments(self, arena, context):
        process = context.return_value
        process.Pipe.side_effect = lambda: (Mock(), Mock())
        fields = Rollouts(12, 4)
        self.addCleanup(fields.close)
        fields.start(lambda: None)
        self.assertEqual([call.kwargs["lane"] for call in arena.call_args_list], fields.lanes[0])
        remote = [call.kwargs["args"] for call in process.Process.call_args_list]
        self.assertEqual([args[1] for args in remote], fields.groups[1:])
        self.assertEqual([args[2] for args in remote], fields.lanes[1:])
        self.assertTrue(all(len(set(row)) == 3 for row in fields.lanes))
