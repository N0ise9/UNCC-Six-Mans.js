"""Check curriculum coverage and worker snapshot boundaries."""
from collections import Counter
import multiprocessing
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from neural_features import INPUTS
from neural_model import Agent
from neural_ppo import Experience, combine
from neural_rollouts import Rollouts, _Policies, _Shard, _contact_grid, arrays, curriculum, partition, restore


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

    def test_gameplay_splits_each_mode_worker_and_total_evenly_including_small_fields(self):
        def balanced(row):
            self.assertTrue(set(row) <= {"matches", "situations"})
            self.assertLessEqual(abs(row.count("matches") - row.count("situations")), 1)

        for fields in range(1, 33):
            for workers in range(1, min(12, fields) + 1):
                with self.subTest(fields=fields, workers=workers):
                    groups = partition(fields, workers)
                    lanes = curriculum(groups, gameplay=True)
                    self.assertEqual(lanes, curriculum(groups, gameplay=True))
                    modes = {1: [], 2: [], 3: []}
                    for group, row in zip(groups, lanes, strict=True):
                        balanced(row)
                        for size, lane in zip(group, row, strict=True):
                            modes[size].append(lane)
                    for row in modes.values():
                        balanced(row)
                    balanced([lane for row in lanes for lane in row])

    def test_gameplay_six_workers_keep_four_seats_and_one_of_each_lane(self):
        fields = Rollouts(12, 6, "cuda", gameplay=True)
        self.addCleanup(fields.close)
        for group, row in zip(fields.groups, fields.lanes, strict=True):
            self.assertEqual(sum(group), 4)
            self.assertCountEqual(row, ["matches", "situations"])
        self.assertEqual(Counter((n, lane) for group, row in zip(fields.groups, fields.lanes)
                                 for n, lane in zip(group, row)),
                         Counter({(n, lane): 2 for n in (1, 2, 3) for lane in ("matches", "situations")}))

    def test_small_gameplay_rollout_trains_every_teammate(self):
        fields = Rollouts(3, 1, gameplay=True)
        self.addCleanup(fields.close)
        self.assertEqual([arena.learner_count for arena in fields.local.arenas], [1, 2, 3])
        self.assertEqual([arena.lane for arena in fields.local.arenas], fields.lanes[0])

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


class SharedWorkerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.process = multiprocessing.get_context("spawn")

    def test_active_game_keeps_its_old_opponent_after_bank_refresh(self):
        actor, first, next_opponent = Agent(), Agent(), Agent()
        bank = _Policies(self.process, actor)
        context = bank.publish(actor, ({"example": 1}, [arrays(first.state_dict())]))
        self.assertEqual(context, ({"example": 1}, 1))
        opponent = restore(Agent(), bank.resolve(context)[1][0])
        bank.publish(actor, ({}, [arrays(next_opponent.state_dict())]))
        for key, value in opponent.state_dict().items():
            torch.testing.assert_close(value, first.state_dict()[key])
            np.testing.assert_array_equal(bank.view(1)[key], next_opponent.state_dict()[key].numpy())

    def test_shared_experience_keeps_time_major_order_and_owned_output(self):
        shards = [_Shard(self.process, seats, 7, True) for seats in (2, 4)]
        batches = []
        for index, shard in enumerate(shards):
            n = 5 * shard.seats
            ids = np.arange(n) + index * 100
            batch = Experience(np.broadcast_to(ids[:, None], (n, INPUTS)).astype(np.float32),
                               np.tile(ids[:, None], (1, 8)).astype(np.int64),
                               np.full((n, 8, 3), index, np.float32), ids.astype(np.float32), ids % 3 == 0,
                               np.full((n, 8), -1, np.int64), np.full((shard.seats, INPUTS), index, np.float32))
            shard.noise(5).fill(123.)
            shard.write(batch, 5)
            self.assertTrue((shard.noise(5) == 123.).all())
            batches.append(batch)
        actual = combine([shard.view(5) for shard in shards], 5)
        expected = combine(batches, 5)
        for shard in shards:
            np.frombuffer(shard.raw, np.uint8).fill(0)
        for key in vars(expected):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))

    def test_field_contact_order_matches_worker_rows_on_cpu_and_cuda(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                fields = Rollouts(2, 2, device, gameplay=True)
                self.addCleanup(fields.close)
                logs = [[[2, -1], [1, 4], [0, 0]], [[3], [0], [2]]]
                shards = [_Shard(self.process, seats, 3, device == "cuda") for seats in (2, 1)]
                for shard, log in zip(shards, logs, strict=True):
                    shard.view(3).states[:, 0] = np.ravel(log)
                offset = int(fields.local is not None)
                if fields.local:
                    def local_run(*args, contact_log=None):
                        if contact_log is not None:
                            contact_log.extend(logs[0])
                        return shards[0].view(3), Counter()
                    fields.local.run = local_run
                fields.policies = Mock()
                fields.shards = shards[offset:]
                fields.children = [(Mock(), Mock()) for _ in fields.shards]
                def run(enabled):
                    fields.receive = Mock(side_effect=[
                        (None, Counter(), 2., ([], [], [], []), log if enabled else None)
                        for log in logs[offset:]])
                    with patch("neural_rollouts.exploration", return_value=[None, None]):
                        return fields.run(None, 3, {"field_play": enabled}, None, None, lambda: None)[0]
                batch = run(True)
                previous = fields.contact_log
                self.assertEqual(previous.shape, (3, 3))
                np.testing.assert_array_equal(previous.ravel(), batch.states[:, 0])
                run(False)
                self.assertIsNone(fields.contact_log)
                logs[1][0][0] = 0
                np.testing.assert_array_equal(previous, [[2, -1, 3], [1, 4, 0], [0, 0, 2]])

    def test_invalid_worker_contacts_never_realign_other_players(self):
        batch = Mock(states=np.zeros((4, 1)))
        for bad in (None, [[1], [2]], [[0, 1], [2, 5]], [[0, -2], [1, 2]], [[1., 2.], [0., 3.]]):
            with self.assertRaisesRegex(ValueError, "contact log"):
                _contact_grid([bad], [batch], 2)

    def test_spawned_field_contacts_exclude_every_kickoff_across_buffer_sizes(self):
        levels = dict(gameplay=True, retention=True, finishing=True, field_play=True)
        context = ({"live": {}, "prior": {}, "timing": {}, "replays": {}}, [])
        scenes = {1: [], 2: [], 3: []}
        actor = Agent().eval()
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                fields = Rollouts(3, 2, device, gameplay=True)
                try:
                    for horizon in (2, 5):
                        batch, _ = fields.run(actor, horizon, levels, context, scenes, lambda: None)
                        self.assertEqual(fields.contact_log.shape, (horizon, 6))
                        kickoff = batch.states[:, 3] > 0
                        self.assertTrue(kickoff.any() and not kickoff.all())
                        codes = fields.contact_log.ravel()
                        self.assertTrue((codes[kickoff] == -1).all())
                        self.assertTrue((codes[~kickoff] >= 0).any())
                    with self.assertRaises(InterruptedError):
                        fields.run(actor, 2, levels, context, scenes, lambda: None,
                                   prepare=Mock(side_effect=InterruptedError))
                    self.assertIsNone(fields.contact_log)
                finally:
                    fields.close()

    def test_spawned_worker_uses_fresh_policy_and_signals_only_finished_batches(self):
        fields = Rollouts(3, 2)
        self.addCleanup(fields.close)
        actor = Agent().eval()
        context = ({"live": {}, "prior": {}, "timing": {}, "replays": {}}, [arrays(Agent().state_dict())])
        scenes = {1: [], 2: [], 3: []}
        def run(horizon, throttle, prepare=None):
            with torch.no_grad():
                actor.prior[0].fill_(-1e9)
                actor.prior[0, throttle] = 0
            batch, _ = fields.run(actor, horizon, Counter(), context, scenes, lambda: None, prepare)
            self.assertEqual(batch.actions.shape, (3 * horizon, 8))
            self.assertTrue((batch.actions[:, 0] == throttle).all())
            return batch
        first = run(5, 0)
        channel = fields.children[0][1]
        with patch.object(channel, "send", wraps=channel.send) as send:
            run(3, 1)
            self.assertEqual(send.call_args.args[0], (3, Counter(), None, None, None))
        run(7, 2)  # Horizon exceeds the shared buffer allocated at spawn.
        self.assertTrue((first.actions[:, 0] == 0).all())
        with self.assertRaises(InterruptedError):
            run(3, 1, Mock(side_effect=InterruptedError))
        with self.assertRaisesRegex(RuntimeError, "unfinished rollout"):
            run(3, 1)
