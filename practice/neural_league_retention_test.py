from io import BytesIO
import json
from unittest import TestCase

import torch

from league_design_lessons import Examples
from league_large_accuracy import Validation
from league_retention import Retention, _LABELS, _PER_GAME, _KEYS
from league_large_cpu import HISTORY, EXTENDED_HISTORY, INPUTS
from league_play_targets import PRIORITY


def game(index, size=16, offset=0):
    x = torch.zeros(size, INPUTS)
    x[:, 0] = index
    x[:, 1] = torch.arange(size)+offset
    history = torch.zeros(size, *HISTORY)
    history[:, 0, 0] = x[:, 1]
    actions, future, play = (torch.zeros(size, width) for width in _LABELS)
    actions[:, :2] = .875
    actions[:, 2:5] = torch.nan
    actions[:, 5] = 1.
    future[:, -1] = x[:, 1]+.1
    play[:, PRIORITY] = 1.
    play[:, -4] = torch.nan
    return Examples(x, history, actions, future, play)


class RetentionTests(TestCase):
    def test_old_examples_keep_short_history_and_new_context_round_trips(self):
        r = Retention()
        r.observe(game(1), 2, "pro", 1)
        old = r.state()
        old["version"] = 1
        rows = old["banks"]["pro", 2]["recent"]
        trained, (clock, x, labels) = rows[0]
        rows[0] = (trained, (clock, x[:, :-128].clone(), labels))
        restored = Retention(old)
        fresh = game(2)
        h = torch.ones(len(fresh.x), *EXTENDED_HISTORY)
        restored.observe(fresh._replace(history=h), 2, "pro", 2)
        bank = Retention(restored.state()).state()["banks"]["pro", 2]["recent"]
        self.assertTrue(torch.equal(bank[0][1][1][:, :-128], x[:, :-128]))
        self.assertFalse(bank[0][1][1][:, -128:].any())
        self.assertTrue(bank[1][1][1][:, -128:].eq(1).all())

    def test_warmup_only_past_distinct_data_and_preserves_observations_and_missing_labels(self):
        r = Retention()
        for i in range(1, 9):
            data = game(i)
            r.observe(data, 3, "ssl", i)
            self.assertIsNone(r.sample("cpu", i))
            data.x.zero_()
        self.assertEqual(r.report()["stored"], 128)
        r.observe(game(9), 3, "ssl", 9)
        batch, source, mode = r.sample("cpu", 9)
        self.assertEqual((source, mode), ("ssl", 3))
        self.assertEqual(len(batch.x), 128)
        self.assertEqual(len(torch.unique(batch.x[:, :2], dim=0)), 128)
        self.assertTrue((batch.x[:, 0] < 9).all())
        self.assertTrue((batch.x[:, 0] > 0).all())
        self.assertTrue(torch.equal(batch.x[:, 1], batch.history[:, 0, 0]))
        self.assertTrue(torch.equal(batch.future[:, -1], batch.x[:, 1]+.1))
        self.assertTrue(batch.actions[:, 2:5].isnan().all())
        self.assertTrue(batch.play[:, -4].isnan().all())
        self.assertTrue((batch.actions[:, 5] == 1.).all())
        self.assertTrue((batch.play[:, -3:] == 0.).all())
        self.assertTrue(all(t.dtype == torch.float32 for t in batch))
        batch.x.zero_()
        self.assertTrue((r.sample("cpu", 9)[0].x[:, 0] > 0).all())

    def test_incomplete_and_validation_rows_cannot_enter_training(self):
        r = Retention()
        data = game(1)
        with self.assertRaises(ValueError):
            r.observe(Validation(data.x, data.history, data.actions, data.actions), 3, "ssl", 1)
        with self.assertRaises(ValueError):
            r.observe(data._replace(play=data.play[:, :-3]), 3, "ssl", 1)
        with self.assertRaises(ValueError):
            r.observe(data, 3, "invalid", 1)
        data.actions.fill_(torch.nan)
        r.observe(data, 1, "elite", 1)
        self.assertEqual(r.report()["stored"], 0)
        # Repeated frozen packets count only once within each game. Identical
        # states from multiple games cannot make a full rehearsal batch.
        for i in range(1, 13):
            r.observe(game(1), 2, "pro", i)
        self.assertIsNone(r.sample("cpu", 13))

    def test_caps_each_game_and_assigns_older_games_reservoir_slots(self):
        r = Retention()
        for i in range(1, 81):
            r.observe(game(i, 64), 2, "elite", i)
            r.observe(game(i, 64, 64), 2, "elite", i)
        self.assertEqual(r.report()["stored"], 42*_PER_GAME)
        bank = r.state()["banks"]["elite", 2]
        self.assertEqual([step for step, _ in bank["recent"]], list(range(67, 81)))
        self.assertEqual(len(bank["archive"]), 28)
        self.assertEqual(bank["older"], 66)
        self.assertTrue(any(step < 39 for step, _ in bank["archive"]))
        # The second chunk has an opportunity to contribute without
        # overweighting long games.
        self.assertTrue(any((data[1][:, 1] >= 64).any() for _, data in bank["recent"]))

    def test_round_robin_budget_and_checkpoint_round_trip(self):
        r = Retention()
        seed = torch.get_rng_state()
        for i, (source, mode) in enumerate(_KEYS):
            for j in range(12):
                step = 12*i+j
                r.observe(game(step), mode, source, step)
        order = [r.sample("cpu", 200)[1:] for _ in _KEYS]
        self.assertEqual(order, list(_KEYS))
        report = r.report()
        self.assertEqual(report["stored"], 9*12*16)
        self.assertEqual(report["reviewed"], 9*12*16)
        self.assertEqual(report["modes"], {"1":576, "2":576, "3":576})
        self.assertEqual(report["sources"], {"pro":576, "elite":576, "ssl":576})
        self.assertEqual(report["rehearsals"], 9)
        self.assertNotIn("banks", json.dumps(report))
        buf = BytesIO()
        torch.save(r.state(), buf)
        buf.seek(0)
        other = Retention(torch.load(buf, weights_only=True))
        self.assertEqual(r.report(), other.report())
        self.assertTrue(torch.equal(seed, torch.get_rng_state()))
        for _ in _KEYS:
            a, b = r.sample("cpu", 200), other.sample("cpu", 200)
            self.assertEqual(a[1:], b[1:])
            for x, y in zip(a[0], b[0], strict=True):
                torch.testing.assert_close(x, y, equal_nan=True)
        for _ in _KEYS:
            self.assertEqual(len(r.sample("cpu", 200)[0].x), 128)
        self.assertIsNone(r.sample("cpu", 200))
        r.observe(game(200), 3, "ssl", 200)
        self.assertEqual(r.sample("cpu", 201)[1:], ("ssl", 3))

    def test_retains_rare_opportunities_and_normal_play(self):
        r = Retention()
        edges = 0
        for i in range(40):
            data = game(i, 160)
            data.actions[:, 5] = 0.
            data.actions[:16, 5] = 1.
            r.observe(data, 2, "elite", i)
            _, (_, _, labels) = r.state()["banks"]["elite", 2]["recent"][-1]
            edges += int(labels[:, 5].sum())
        self.assertGreater(edges, 2 * 40 * 16 * .1)
        self.assertLess(edges, 40*16*.8)

    def test_bad_counters_and_nonfinite_priority_are_rejected_on_load(self):
        r = Retention()
        r.observe(game(1), 1, "pro", 1)
        state = r.state()
        with self.assertRaises(ValueError):
            Retention(dict(state, cursor=len(_KEYS)))
        labels = state["banks"]["pro", 1]["recent"][0][1][2]
        labels[0, -_LABELS[2]+PRIORITY] = torch.nan
        with self.assertRaises(ValueError):
            Retention(state)
