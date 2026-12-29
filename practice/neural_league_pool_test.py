"""Historical opponents are isolated snapshots with bounded, repeatable selection."""
from copy import deepcopy
from io import BytesIO
from unittest import TestCase

import torch

from league_pool import CAPACITY, Pool


def actor(update):
    return dict(update=update, model={"weights": torch.tensor([update])},
                moves=[torch.tensor([update+1])], precision=update > 0)


def result(update, edges=(2, 2, 2), *, promoted=False, games=8, against=0):
    modes = {}
    for mode, edge in enumerate(edges, 1):
        wins = (games+edge)//2
        losses = wins-edge
        modes[str(mode)] = dict(headToHead=dict(games=games, wins=wins, losses=losses,
                                                 draws=games-wins-losses, goalsFor=wins, goalsAgainst=losses))
    overall = {k: sum(row["headToHead"][k] for row in modes.values()) for k in modes["1"]["headToHead"]}
    total = 144 if games == 24 else 72
    return dict(candidateUpdate=update, championUpdate=against, promote=promoted, modes=modes,
                completed=total, total=total,
                headToHead=overall, seed=101, scores={}, candidateNexto={"wins": 0})


class HistoricalPool(TestCase):
    def test_migrate_only_available_exact_versions_without_changing_index(self):
        recent = [actor(i) for i in (7, 13, 25)]
        pool = Pool(history=recent, exams=[result(6), result(7), result(13, (0, 0, 0)), result(29)],
                    champion=actor(0))
        self.assertEqual([s["update"] for s in pool.snapshots], [7])
        self.assertEqual(pool.roster(recent), recent)
        report = pool.report(recent, actor(0), 0)
        self.assertEqual(report, dict(recent=3, retained=1, capacity=6, distinct=3,
                                      selected="retained", updates=[7]))
        self.assertEqual(pool.report(recent[1:], actor(0), 2)["selected"], "retained")
        self.assertEqual(pool.roster(recent[1:])[2]["update"], 7)

    def test_retain_specialists_and_overall_success_beyond_rolling_history(self):
        pool = Pool()
        for i, edges in enumerate(((6, 6, 6), (8, -2, -6), (-6, 8, -2), (-6, -2, 8)), 1):
            pool.consider(actor(i), result(i, edges))
        pool.consider(actor(5), result(5, promoted=True))
        for i in range(6, 100):
            pool.consider(actor(i), result(i, (2, 2, 0), against=5))
            self.assertLessEqual(len(pool.snapshots), CAPACITY)
        self.assertEqual([s["update"] for s in pool.snapshots], [1, 2, 3, 4, 5, 99])
        recent = [actor(i) for i in range(100, 108)]
        self.assertEqual(len(pool.roster(recent)), 14)
        self.assertEqual(pool.report(recent, actor(5), 0)["distinct"], 13)

    def test_only_completed_positive_direct_records_retained(self):
        pool = Pool()
        bad = result(1, (-2, 0, 1))
        bad["candidateNexto"]["wins"] = 24
        pool.consider(actor(1), bad)
        self.assertFalse(pool.snapshots)
        for change in (dict(completed=71), dict(promote=None), dict(candidateUpdate=5)):
            with self.assertRaises(ValueError):
                pool.consider(actor(1), dict(result(1), **change))
        inconsistent = result(1)
        inconsistent["headToHead"]["goalsFor"] += 1
        with self.assertRaises(ValueError):
            pool.consider(actor(1), inconsistent)
        # Confirmed result with 72 direct games, no direct lead but strong in doubles.
        pool.consider(actor(2), result(2, (-4, 6, -2), games=24))
        self.assertEqual([s["update"] for s in pool.snapshots], [2])

    def test_no_test_data_and_no_tensor_aliases_follow_a_policy(self):
        packet, exam = actor(31), result(31)
        pool = Pool()
        pool.consider(packet, exam)
        packet["model"]["weights"].zero_()
        packet["moves"][0].zero_()
        exam["headToHead"]["wins"] = 0
        kept = pool.snapshots[0]
        self.assertEqual(kept["model"]["weights"].item(), 31)
        self.assertEqual(kept["moves"][0].item(), 32)
        self.assertTrue(kept["precision"])
        self.assertEqual(set(pool.state()["entries"][0]), {"snapshot", "scores", "promoted", "against"})
        self.assertEqual(pool.state()["entries"][0]["scores"][0], (24, 6, 6))

    def test_current_champion_excluded_and_selection_survives_torch_restart(self):
        pool = Pool()
        champion = actor(7)
        history = [actor(i) for i in (6, 8, 9, 10)]
        for i in (4, 5, 6, 7):
            pool.consider(actor(i), result(i, promoted=i == 7))

        def choose(p, n):
            index = p.choose(history, champion, n)
            return p.roster(history)[index]["update"]
        first = [choose(pool, n) for n in range(1, 4)]
        stream = BytesIO()
        torch.save(pool.state(), stream)
        stream.seek(0)
        restored = Pool(torch.load(stream, weights_only=True))
        second = [choose(pool, n) for n in range(4, 7)]
        self.assertEqual(second, [choose(restored, n) for n in range(4, 7)])
        self.assertEqual(set((first+second)[::2]), {4, 5, 6})
        self.assertEqual(set((first+second)[1::2]), {8, 9, 10})
        only_reigning = [champion]
        index = pool.choose(only_reigning, champion, 7)
        self.assertNotEqual(pool.roster(only_reigning)[index]["update"], 7)
        initial = Pool()
        self.assertEqual(initial.choose([actor(0)], actor(0), 0), 0)
        self.assertEqual(initial.choose([actor(-1)], actor(0), 0), 0)

    def test_corrupt_saved_pool_rejected(self):
        pool = Pool()
        pool.consider(actor(5), result(5))
        duplicate = deepcopy(pool.state())
        duplicate["entries"] *= 2
        with self.assertRaises(ValueError):
            Pool(duplicate)
        broken = deepcopy(pool.state())
        broken["entries"][0]["scores"][0] = (32, 2, 6)
        with self.assertRaises(ValueError):
            Pool(broken)

    def test_specialist_rotation_deduplicates_overlaps_and_preserves_pool_counts(self):
        pool, champion = Pool(), actor(7)
        history = [actor(i) for i in (1, 2, 3)]
        for i in (3, 4, 7):
            pool.consider(actor(i), result(i, promoted=i == 7))
        skills = [actor(i) for i in (9, 8, 9, 7, 3, 2)]
        roster = pool.roster(history, iter(skills))
        self.assertEqual([s["update"] for s in roster], [1, 2, 3, 4, 7, 8, 9])
        rotation = []
        for comparison in range(1, 13):
            index = pool.choose(history, champion, comparison, iter(skills))
            report = pool.report(history, champion, index, reversed(skills))
            expected = ("specialist", "retained", "recent")[comparison % 3]
            self.assertEqual(report, dict(recent=3, retained=2, distinct=4, capacity=6,
                                          updates=[3, 4], selected=expected))
            rotation.append(roster[index]["update"])
        self.assertEqual(set(rotation[2::3]), {2, 3, 8, 9})
        self.assertEqual(set(rotation[::3]), {4})
        self.assertEqual(set(rotation[1::3]), {1})

    def test_all_specialists_can_rotate_without_expanding_generalist_capacity(self):
        pool, champion = Pool(), actor(0)
        for i in range(1, 7):
            pool.consider(actor(i), result(i))
        recent = [actor(i) for i in range(7, 15)]
        skills = [actor(i) for i in range(15, 33)]
        for n in range(1, 55):
            pool.choose(recent, champion, n, skills)
        restored = Pool(deepcopy(pool.state()))
        self.assertEqual(len(restored.last), 32)
        self.assertEqual(len(restored.snapshots), 6)
        self.assertEqual(restored.choose(recent, champion, 57, reversed(skills)),
                         pool.choose(recent, champion, 57, skills))
        with self.assertRaises(ValueError):
            pool.roster(recent, skills+[actor(33)])
        with self.assertRaises(ValueError):
            Pool(dict(pool.state(), last=dict.fromkeys(range(33), 1)))
