"""Manual practice commands must use the same learner as the dashboard."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import run


class PracticeCommands(TestCase):
    def setUp(self):
        home = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(run, "HOME", Path(home)))

    def test_large_league_status_uses_active_driver_instead_of_earlier_trainers(self):
        folder = run.HOME / "competitive"
        (folder / "league").mkdir(parents=True)
        (folder / "enabled").touch()
        (folder / "league/large.enabled").touch()
        (run.HOME / "academy").mkdir()
        (run.HOME / "academy/enabled").touch()
        with redirect_stdout(StringIO()) as out:
            run.status()
        self.assertIn("Waiting for the first", out.getvalue())
        current = dict(large=True, offset=1000, trained=250, validation=50, champion=1200,
                       stage="confirmation", games=28, planned=72, candidate=1240)
        (folder / "status.json").write_text(json.dumps(dict(phase="learning", architecture=current)))
        with redirect_stdout(StringIO()) as out:
            run.status()
        for text in ("Autonomous League", "Learner 1,250", "champion 1,200", "Candidate 1,240", "28/72"):
            self.assertIn(text, out.getvalue())
        self.assertNotIn("Academy", out.getvalue())

    def test_manual_training_uses_neural_environment_and_propagates_exit_code(self):
        root = Path(run.__file__).resolve().parent
        for args in ([], ["--episodes", "125", "--workers", "2", "--cpu"], ["--workers", "12"]):
            with self.subTest(args=args), patch("sys.argv", ["run.py", "train", *args]), \
                    patch.object(run.subprocess, "call", return_value=7) as launch, \
                    self.assertRaises(SystemExit) as result:
                run.main()
            self.assertEqual(result.exception.code, 7)
            launch.assert_called_once_with(
                [root / ".local/neural311/Scripts/python.exe", "-u", root / "neural_train.py", *args],
                cwd=root)

    def test_status_reports_neural_progress_even_with_archived_rule_data(self):
        with TemporaryDirectory() as folder, patch.object(run, "HOME", Path(folder)):
            (run.HOME / "training.json").write_text('{"generation": 9999}')
            out = StringIO()
            with redirect_stdout(out):
                run.status()
            self.assertIn("No training report", out.getvalue())
            (run.HOME / "neural").mkdir()
            data = dict(generation=125, steps=7000, phase="learning", device="cuda",
                        champions={"2": 100}, library=dict(trained=37, held=8))
            (run.HOME / "neural/status.json").write_text(json.dumps(data))
            out = StringIO()
            with redirect_stdout(out):
                run.status()
            for label in ("generation 125", "7,000 decisions", "37 trained", "8 held out", "2v2"):
                self.assertIn(label, out.getvalue())
            self.assertNotIn("9999", out.getvalue())

    def test_manual_match_training_and_status_only_after_full_suite_is_complete(self):
        from academy_curriculum import DRIVING
        from academy_suite import ORDER, title

        root = Path(run.__file__).resolve().parent
        for name in ("academy", "match"):
            (run.HOME / name).mkdir()
            (run.HOME / name / "enabled").touch()
        report = dict(version=1, skill=title(ORDER[-1]), phase="mastered",
                      suite=dict(active=ORDER[-1], completed=list(ORDER), finished=True, lessons=list(ORDER)),
                      curriculum=dict(level=len(DRIVING), levels=len(DRIVING), name="Final"))
        (run.HOME / "academy/status.json").write_text(json.dumps(report))
        (run.HOME / "match/status.json").write_text(json.dumps(dict(
            generation=24, approvedGeneration=3, phase="learning", stage=2, stageName="Breakaways",
            totals=dict(games=500, decisions=31000))))
        args = ["--workers", "3", "--cpu"]
        with patch("sys.argv", ["run.py", "train", *args]), patch.object(run.subprocess, "call", return_value=0) as launch, \
                self.assertRaises(SystemExit) as result:
            run.main()
        self.assertEqual(result.exception.code, 0)
        launch.assert_called_once_with(
            [root / ".local/neural311/Scripts/python.exe", "-u", "-B", root / "match_train.py", *args], cwd=root)
        with redirect_stdout(StringIO()) as out:
            run.status()
        for text in ("Skills completed", "Stage 2", "generation 24", "500 training scrimmages", "31,000 decisions"):
            self.assertIn(text, out.getvalue())

    def test_academy_manual_train_and_status_do_not_use_legacy_model(self):
        root = Path(run.__file__).resolve().parent
        folder = run.HOME / "academy"
        folder.mkdir()
        (folder / "enabled").touch()
        with patch("sys.argv", ["run.py", "train"]), patch.object(run.subprocess, "call", return_value=0) as launch, \
                self.assertRaises(SystemExit) as result:
            run.main()
        self.assertEqual(result.exception.code, 0)
        launch.assert_called_once_with(
            [root / ".local/neural311/Scripts/python.exe", "-u", "-B", root / "academy_train.py"], cwd=root)
        (folder / "status.json").write_text(json.dumps(dict(
            generation=2, steps=550, phase="exam", current=dict(passed=17, total=20), exams=[dict(passed=46, total=50)])))
        with redirect_stdout(StringIO()) as out:
            run.status()
        for text in ("Ground driving", "generation 2", "550 optimizer updates", "Current 17/20", "Exam 1 46/50"):
            self.assertIn(text, out.getvalue())
        (folder / "status.json").write_text(json.dumps(dict(
            skill="Car control", curriculum=dict(level=2, levels=7, name="Variation"),
            suite=dict(completed=["driving"], lessons=[{}, {}]), reward=dict(mean=.628))))
        with redirect_stdout(StringIO()) as out:
            run.status()
        for text in ("Car control", "Level 2 of 7", "Skills completed 1/2", "62.80/100"):
            self.assertIn(text, out.getvalue())
