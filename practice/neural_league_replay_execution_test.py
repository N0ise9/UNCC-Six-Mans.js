"""Anonymous replay-to-RocketSim checks on both team colors."""
import json
import pickle
import unittest
from unittest.mock import patch

import numpy as np

import league_replay_execution as execution
from match_freedom import Direct, SHAPES


def approach(size=1, side=0):
    # The last player of the selected color drives straight through a
    # stationary ball. Blue and Orange occupy separate replay blocks.
    rows = np.zeros((91, 16+42*size), np.float32)
    rows[:, 0] = np.arange(len(rows))/30
    rows[:, 1] = size
    rows[:, 3] = 177
    rows[:, 4:6] = 1, 2
    rows[:, 9] = 93.14
    cars = rows[:, 16:].reshape(len(rows), 2*size, 21)
    cars[:, :, 0] = (np.arange(2*size)-size)*700 + 350
    cars[:, :, 1] = 3400
    cars[:, :, 2] = 17
    cars[:, :, 9] = 1
    cars[:, :, 13] = 50
    direction = 1-2*side
    target = cars[:, (1+side)*size-1]
    target[:, 0] = 0
    target[:, 1] = direction*((rows[:, 0]-2)*900-125)
    target[:, 4] = direction*900
    target[:, 8] = direction*2**-.5
    target[:, 9] = 2**-.5
    target[:, 14] = 1.
    rows[60:, 8] = (rows[60:, 0]-2)*direction*1200
    rows[60:, 11] = direction*1200
    return rows


def constant(throttle):
    arrays = tuple(np.zeros(shape, np.float32) for shape in SHAPES)
    arrays[-1][0] = 4*throttle
    return Direct(arrays, precision=True)


class ReplayExecution(unittest.TestCase):
    def test_order_history_and_ownership(self):
        for size in (1, 2, 3):
            for side in (0, 1):
                raw = approach(size, side)
                original = raw.copy()
                case, = execution.cases(raw)
                self.assertEqual((case.size, case.slot), (size, 2*(size-1)+side))
                self.assertAlmostEqual(case.arrival+case.history[-1, 0], 2.)
                self.assertGreater(case.arrival, .5)
                snapshot = case.history[:, 16:].reshape(len(case.history), -1, 21)
                self.assertEqual(snapshot[0, case.slot, 4], (1-2*side)*900)
                self.assertFalse(snapshot[-1, :, 14:].any())
                self.assertFalse(np.shares_memory(case.history, raw))
                np.testing.assert_array_equal(raw, original)
                self.assertLess(len(pickle.dumps(case)), 8192)
                np.testing.assert_array_equal(pickle.loads(pickle.dumps(case)).history, case.history)

    def test_balance(self):
        games = []
        for index, color in enumerate((0, 0, 0, 1)):
            game = approach(2, color)
            game[:, 0] += index*4
            game[:, 2] = index
            games.append(game)
        games = np.concatenate(games)
        self.assertEqual({case.slot % 2 for case in execution.cases(games)}, {0, 1})
        self.assertEqual(len(execution.cases(games, limit=1)), 1)
        self.assertEqual(execution.cases(games, limit=0), [])

    def test_reject_ambiguous_missing_and_accidental_touches(self):
        for split in (31, 54, 62):
            game = approach()
            game[split:, 2] += 1
            self.assertEqual(execution.cases(game), [])
        game = approach()
        game[59:62, 37:39] = 190, 0
        self.assertEqual(execution.cases(game), [])
        game = approach()
        game[60:, 11:13] = 0, 1400  # floor bounce
        self.assertEqual(execution.cases(game), [])
        game = approach()
        game[:, 17] = -125  # no approach
        self.assertEqual(execution.cases(game), [])
        game = approach()
        game[:50, 6] = 1
        self.assertEqual(execution.cases(game), [])
        game = approach()
        game[:50, 18] = 90
        self.assertEqual(execution.cases(game), [])
        self.assertEqual(execution.cases(approach()[:63]), [])

    def test_actual_closed_loop_and_no_future_controls(self):
        examples = []
        for size, color in ((1, 0), (2, 1), (3, 0)):
            rows = approach(size, color)
            case, = execution.cases(rows)
            cars = rows[:, 16:].reshape(len(rows), -1, 21)
            cars[rows[:, 0] >= case.history[-1, 0], :, 14:] = np.nan
            copy, = execution.cases(rows)
            np.testing.assert_array_equal(case.history, copy.history)
            examples.append(copy)
        result = execution.evaluate(examples, constant(1), constant(-1))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), dict(
            attempts=3, candidate=dict(contacts=3, directions=3),
            baseline=dict(contacts=0, directions=0)))

    def test_wrong_direction_or_inherited_momentum(self):
        case, = execution.cases(approach())
        slot = int(case.arrival*15)
        bad = (0., -1400., 0.)
        good = (0., 1400., 0.)
        for result, contacts in (((slot, good, None), 1), ((slot, bad, good), 1),
                                  ((slot, good, bad), 1), ((slot, (0, 1, 0), good), 1),
                                  ((slot+7, good, good), 0), (None, 0)):
            with patch.object(execution, "_drive", return_value=result):
                report = execution.evaluate([case], constant(1), constant(1))
                self.assertEqual(report["candidate"], dict(contacts=contacts, directions=0))
                self.assertEqual(report["baseline"], report["candidate"])


if __name__ == "__main__":
    unittest.main()
