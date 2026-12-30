from copy import deepcopy
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import league_progress as progress


def validation():
    event = dict(matched=6, predicted=10, presses=15)
    return dict(steer=.17, throttle=.11, pitch=.28, yaw=.16, roll=None, buttons=.73,
                changes=dict(mae=.54), planning=dict(games=9,
                    timing=dict(jump=event, boost=dict(matched=0, predicted=0, presses=4)),
                    horizons=[dict(ms=100, brier=.06)]))


class LearningProgressTests(TestCase):
    def setUp(self):
        self.search = dict(trained=78, offset=2000)
        self.student = SimpleNamespace(model="live")
        self.panel = self.enterContext(patch.object(progress, "ReplayBenchmark"))
        self.panel.return_value.measure.return_value = validation()
        self.panel.return_value.keys = ["locked"]
        self.packet = self.enterContext(patch.object(progress, "packet"))
        self.worker = self.enterContext(patch.object(progress, "DrillWorker")).return_value
        self.worker.busy = False
        self.worker.poll.return_value = None
        self.p = progress.Progress("root", self.search)
        self.tick = lambda: self.p.tick(self.student, "inverse", "template")
        self.scores = dict(approaches=85, recovery=8, positioning=0, defense=5)

    def test_alignment_between_replays_background_results_and_resume(self):
        self.tick()
        self.packet.assert_called_once_with("live", 2078, "template")
        self.assertEqual(self.p.state["pending"], 78)
        self.search.update(trained=177, stage="confirmation")
        self.worker.poll.return_value = (2078, self.scores)
        self.tick()
        self.assertEqual(len(self.p.state["rows"]), 1)
        row = self.p.state["rows"][0]
        self.assertEqual(row["trained"], 78)
        self.assertEqual(row["values"]["defense"], 5)
        self.assertEqual(row["values"]["jump"], .48)
        self.assertEqual(row["values"]["jumpRecall"], .4)
        self.assertEqual(row["values"]["jumpPrecision"], .6)
        self.assertEqual(row["values"]["boost"], 0.)
        self.assertNotIn("boostPrecision", row["values"])
        self.assertNotIn("roll", row["values"])
        self.assertEqual(row["values"]["forecast100"], .06)
        self.assertNotIn("pending", self.p.state)
        self.p = progress.Progress("root", json.loads(json.dumps(self.search)))
        self.p.search.update(trained=178)
        self.tick()
        self.panel.assert_called_with("root", ["locked"])
        self.assertEqual([r["trained"] for r in self.p.state["rows"]], [78, 178])
        self.assertEqual(self.p.state["best"]["jump"]["trained"], 78)

    def test_exactly_once_on_resume_and_no_relabelling_after_interruption(self):
        self.tick()
        self.p = progress.Progress("root", self.search)
        self.tick()
        self.assertEqual(len(self.p.state["rows"]), 1)
        self.assertEqual(self.worker.submit.call_count, 2)
        self.search["trained"] += 3
        self.p = progress.Progress("root", self.search)
        self.tick()
        self.assertNotIn("pending", self.p.state)
        self.assertTrue(self.p.state["drillIssue"])
        self.assertEqual(self.worker.submit.call_count, 2)

    def test_failures_do_not_score_or_switch_inputs(self):
        self.panel.return_value.measure.side_effect = FileNotFoundError()
        self.worker.submit.side_effect = MemoryError()
        with self.assertLogs(level="ERROR"):
            self.tick()
        self.assertEqual(self.p.state["rows"], [])
        self.assertTrue(self.p.state["drillIssue"])
        self.assertTrue(self.p.state["replayIssue"])
        self.panel.return_value.measure.side_effect = None
        self.worker.submit.side_effect = None
        self.search["trained"] += 100
        self.tick()
        self.assertNotIn("replayIssue", self.p.state)
        self.worker.poll.return_value = (2078, self.scores)
        with self.assertLogs(level="ERROR"):
            self.p.poll()
        self.assertNotIn("defense", self.p.state["best"])
        self.assertNotIn("pending", self.p.state)

    def test_incomplete_or_busy_drills_leave_exact_gaps(self):
        self.tick()
        self.search["trained"] += 100
        self.worker.busy = True
        self.tick()
        self.worker.submit.assert_called_once()
        self.assertEqual(self.p.state["pending"], 78)
        self.worker.poll.return_value = (2078, self.scores)
        self.p.poll()
        self.assertNotIn("defense", self.p.state["rows"][1]["values"])
        self.assertEqual(self.p.state["best"]["defense"]["trained"], 78)
        self.p.close()
        self.worker.close.assert_called_once()

    def test_bounded_history_keeps_exact_recent_windows_and_lifetime_records(self):
        data = deepcopy(self.p.state)
        for i in range(5000):
            value = .01 if i == 2 else .1
            progress.record(data, i*100, dict(buttons=1-value, steer=value, forecast250=value))
        rows = data["rows"]
        self.assertEqual(len(rows), 160)
        self.assertEqual(rows[0]["trained"], 0)
        self.assertNotIn(200, [r["trained"] for r in rows])
        self.assertEqual([r["trained"] for r in rows[-96:]], list(range(490400, 500000, 100)))
        self.assertTrue(all(row["trained"] == 200 for row in data["best"].values()))
