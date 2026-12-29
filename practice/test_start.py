import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import start


@skipUnless(sys.platform == "win32", "Windows directory junction")
class RelocatedStorageTests(TestCase):
    def test_checkpoints_use_physical_volume_and_dashboard_stays_in_profile(self):
        import _winapi

        with TemporaryDirectory() as folder:
            root = Path(folder)
            local, data = root / "profile", root / "training data"
            local.mkdir()
            data.mkdir()
            entry = local / "Norm Practice"
            _winapi.CreateJunction(str(data), str(entry))
            try:
                # Import as a new driver would after a reboot. A path through
                # the junction can stall Windows temporary file creation.
                subprocess.run([sys.executable, "-c", """
from pathlib import Path
import sys
import start
from policy import HOME, MATCH, Model
assert HOME == Path(sys.argv[1]).resolve()
assert start.STUDY == Path(sys.argv[2]) / "Norm Replay Study"
model = Model()
for count in (1, 2):
    model.counts["updates"] = count
    model.save(MATCH)
assert Model.load(MATCH).counts["updates"] == 2
""", str(data), str(local)], cwd=start.PRACTICE, env={**os.environ, "LOCALAPPDATA": str(local)},
                               check=True, timeout=15)
                self.assertTrue((entry / "matches.json").samefile(data / "matches.json"))
            finally:
                entry.rmdir()


class PracticeStartTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        root = self.home / "Desktop" / "source folder"
        self.bot = self.home / "Desktop" / "NormRelease" / "NormJS"
        self.bot.mkdir(parents=True)
        (self.bot / "Norm.exe").touch()
        (self.bot / ".env").write_text("private credentials", encoding="utf-8")
        study = self.home / "study folder"
        study.mkdir()
        self.enterContext(patch.multiple(start, HOME=self.home, PRACTICE=root / "practice", ROOT=root, LOGS=self.home / "logs",
                                         STUDY=study, STUDY_LOCK=study / "running.json",
                                         REPLAY_LOCK=self.home / "replays.pid", BOT_FOLDER=self.home / "bot-home.txt"))
        self.enterContext(patch.dict(os.environ, NORM_HOME=""))
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.processes = self.enterContext(patch("start.psutil.process_iter", return_value=[]))
        self.enterContext(patch("start.shutil.which", return_value="node.exe"))
        self.exclusive = self.enterContext(patch("start.exclusive"))
        self.server = self.enterContext(patch("start.ensure_local_server"))
        self.host = self.enterContext(patch("start.host_running", return_value=True))
        self.open = self.enterContext(patch("start.os.startfile", create=True))
        self.popen = self.enterContext(patch("start.subprocess.Popen"))
        self.messages = self.enterContext(patch("builtins.print"))

    def publish(self):
        for name in ("study-data.js", "practice-data.js", "Study.html"):
            (start.STUDY / name).write_text("ready")

    def test_training_control_only_launches_the_learner(self):
        with patch("start.start_watcher", return_value=None) as watcher:
            start.start(training_only=True)
        watcher.assert_called_once_with("training", start.REPLAY_LOCK, "practice-replays.mjs", train=True)
        self.server.assert_not_called()
        self.host.assert_not_called()
        self.open.assert_not_called()

    def enable_academy(self):
        folder = self.home / "academy"
        folder.mkdir()
        (folder / "enabled").touch()
        (folder / "paused").touch()
        return folder

    def test_academy_starts_only_new_gpu_learner_and_dashboard(self):
        academy = self.enable_academy()
        self.bot.joinpath(".env").unlink()
        def launch(cmd, **opts):
            self.assertTrue(opts["creationflags"] & start.subprocess.CREATE_NO_WINDOW)
            if "academy_train.py" in cmd:
                (academy / "status.json").write_text(json.dumps(
                    dict(version=1, skill="Ground driving", pid=91, phase="learning")))
                return Mock(pid=91, poll=Mock(return_value=None))
            start.STUDY_LOCK.write_text(json.dumps({"pid": 93}))
            self.publish()
            return Mock(pid=93, poll=Mock(return_value=None))

        self.popen.side_effect = launch
        start.start()
        self.assertEqual([call.args[0] for call in self.popen.call_args_list], [
            [str(start.PRACTICE / ".local/neural311/Scripts/python.exe"), "-u", "-B", "academy_train.py", "--watch"],
            ["node.exe", str(start.ROOT / "scripts/study-watch.mjs"), "--watch"],
        ])
        self.assertTrue((self.home / "training.paused").exists())
        self.assertTrue((self.home / "replays.stop").exists())
        self.assertFalse((academy / "paused").exists())
        self.assertFalse(start.BOT_FOLDER.exists())
        self.server.assert_not_called()
        self.host.assert_not_called()
        self.open.assert_called_once()

    def test_academy_report_retries_a_concurrent_windows_publication(self):
        record = dict(version=1, skill="Ground driving", phase="learning", generation=33)
        with patch.object(Path, "read_bytes", side_effect=[PermissionError(), json.dumps(record).encode()]), \
                patch("start.sleep") as delay:
            self.assertEqual(start.academy_report(), record)
            delay.assert_called_once()
        with patch.object(Path, "read_bytes", side_effect=PermissionError()), patch("start.sleep"), \
                self.assertRaises(PermissionError):
            start.academy_report()

    def test_academy_control_allows_the_venv_child_but_ignores_a_previous_pid(self):
        academy = self.enable_academy()
        def report(pid):
            (academy / "status.json").write_text(json.dumps(
                dict(version=1, skill="Ground driving", pid=pid, phase="starting")))

        self.popen.return_value = Mock(pid=80, poll=Mock(return_value=None))
        report(6)
        with patch.object(start.psutil, "Process") as process, patch("start.sleep") as delay:
            process.return_value.children.return_value = [Mock(pid=81)]
            delay.side_effect = lambda seconds: report(81)
            start.start(training_only=True)
            delay.assert_called_once()
        self.popen.assert_called_once()
        self.server.assert_not_called()
        self.open.assert_not_called()

    def test_academy_wont_resume_a_stopping_worker_or_overlap_legacy(self):
        academy = self.enable_academy()
        with patch("start.running", return_value=True), self.assertRaisesRegex(RuntimeError, "checkpoint"):
            start.start(training_only=True)
        with patch("start.running", side_effect=lambda name: name == "neural"), \
                self.assertRaisesRegex(RuntimeError, "previous trainer"):
            start.start(training_only=True)
        self.assertTrue((academy / "paused").exists())
        (academy / "paused").unlink()
        with patch("start.running", return_value=True):
            start.start(training_only=True)
        self.popen.assert_not_called()

    def test_legacy_and_intermediate_passes_can_resume_the_next_level(self):
        academy = self.enable_academy()
        status = academy / "status.json"
        self.popen.return_value = Mock(pid=80, poll=Mock(return_value=None))
        for course in ({}, {"curriculum": {"level": 2, "levels": 4}},
                       {"curriculum": {"level": 4, "levels": 4}},
                       {"curriculum": {"level": 7, "levels": 7}}):
            previous = dict(version=1, skill="Ground driving", pid=20, phase="mastered", **course)
            status.write_text(json.dumps(previous))
            with self.subTest(course=course), patch("start.sleep") as delay:
                delay.side_effect = lambda seconds: status.write_text(json.dumps(
                    dict(previous, pid=80, phase="starting")))
                start.start(training_only=True)
                delay.assert_called_once()
        self.assertEqual(self.popen.call_count, 4)

    def test_dashboard_and_launcher_agree_on_current_curriculum_length(self):
        reader = Path(__file__).resolve().parent.parent / "scripts/practice-academy.mjs"
        levels = re.search(r"export const drivingLevels\s*=\s*(\d+);", reader.read_text(encoding="utf-8"))
        self.assertIsNotNone(levels)
        self.assertEqual(int(levels[1]), len(start.DRIVING))

    def mastered_suite(self):
        academy = self.enable_academy()
        (academy / "status.json").write_text(json.dumps(
            dict(version=1, skill=start.title(start.ORDER[-1]), pid=20, phase="mastered",
                 suite=dict(active=start.ORDER[-1], completed=list(start.ORDER), finished=True),
                 curriculum=dict(level=len(start.DRIVING), levels=len(start.DRIVING)))))
        return academy

    def test_match_launcher_requires_a_finished_academy_and_its_own_live_worker(self):
        match = self.home / "match"
        match.mkdir()
        (match / "enabled").touch()
        (match / "paused").touch()
        with self.assertRaisesRegex(RuntimeError, "completed Academy"):
            start.start_match()
        academy = self.mastered_suite()
        (match / "status.json").write_text(json.dumps(dict(version=1, phase="learning", pid=79)))
        self.popen.return_value = Mock(pid=80, poll=Mock(return_value=None))

        def active(task):
            return task == "match" and self.popen.called

        with patch("start.running", side_effect=active), patch("start.sleep") as delay, patch.object(start.psutil, "Process") as process:
            process.return_value.children.return_value = [Mock(pid=81)]
            delay.side_effect = lambda _: (match / "status.json").write_text(json.dumps(
                dict(version=1, phase="starting", pid=81)))
            start.start(training_only=True)
            delay.assert_called_once()
            start.start(training_only=True)
            self.popen.assert_called_once()
            self.assertFalse((match / "paused").exists())
            (match / "paused").touch()
            with self.assertRaisesRegex(RuntimeError, "checkpoint"):
                start.start(training_only=True)
        self.assertEqual(self.popen.call_args.args[0], [
            str(start.PRACTICE / ".local/neural311/Scripts/python.exe"), "-u", "-B", "match_train.py", "--watch"])
        self.assertFalse(start.match_ready(Mock(pid=81)))
        self.assertTrue((academy / "paused").exists())
        self.assertTrue((self.home / "training.paused").exists())
        self.assertTrue((self.home / "replays.stop").exists())
        self.open.assert_not_called()
        self.server.assert_not_called()
        self.host.assert_not_called()

    def test_competitive_is_an_independent_resumable_choice_without_lan(self):
        self.mastered_suite()
        match = self.home / "match"
        match.mkdir()
        for marker in ("paused", "training.pt", "enabled"):
            (match / marker).touch()
        folder = self.home / "competitive"
        folder.mkdir()
        (folder / "paused").touch()
        (folder / "status.json").write_text(json.dumps(dict(version=2, league=True, pid=81, phase="learning")))
        self.popen.return_value = Mock(pid=81, poll=Mock(return_value=None))
        with patch("start.running", side_effect=lambda task: task == "competitive" and self.popen.called):
            start.start(training_only=True, trainer="competitive")
            start.start(training_only=True)
            with self.assertRaisesRegex(RuntimeError, "Pause Autonomous League"):
                start.start_match()
        self.popen.assert_called_once()
        self.assertEqual(self.popen.call_args.args[0][-2:], ["league_train.py", "--watch"])
        self.assertTrue((match / "paused").exists())
        self.assertTrue((folder / "enabled").exists())
        self.assertFalse((folder / "paused").exists())
        self.server.assert_not_called()
        self.host.assert_not_called()
        self.open.assert_not_called()
        with patch("start.running", return_value=False):
            start.start_match()
        self.assertFalse((folder / "enabled").exists())
        self.assertTrue((folder / "status.json").exists())

    def test_competitive_start_rejects_overlapping_trainers_and_stale_receipts(self):
        self.mastered_suite()
        match = self.home / "match"
        match.mkdir()
        (match / "enabled").touch()
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            start.start_competitive()
        (match / "training.pt").touch()
        with patch("start.running", side_effect=lambda task: task == "match"):
            with self.assertRaisesRegex(RuntimeError, "Pause the other trainer"):
                start.start_competitive()
        self.popen.assert_not_called()
        self.assertFalse((self.home / "competitive/enabled").exists())

    def test_complete_suite_switches_only_when_opted_in_and_never_starts_lan(self):
        self.mastered_suite()
        match = self.home / "match"
        match.mkdir()
        (match / "enabled").touch()
        (match / "paused").touch()
        with patch("start.running", side_effect=lambda task: task == "academy"), self.assertRaisesRegex(RuntimeError, "previous trainer"):
            start.start(training_only=True)
        self.assertTrue((match / "paused").exists())
        self.popen.assert_not_called()
        start.STUDY_LOCK.write_text('{"pid":21}')
        self.publish()
        with patch("start.start_match", return_value=None) as trainer, patch("start.start_watcher", return_value=None) as watcher:
            start.start()
            trainer.assert_called_once_with()
            watcher.assert_called_once_with("study", start.STUDY_LOCK, "study-watch.mjs")
        self.open.assert_called_once()
        self.server.assert_not_called()
        self.host.assert_not_called()

    def test_mastered_suite_only_opens_dashboard(self):
        self.mastered_suite()
        start.STUDY_LOCK.write_text('{"pid":21}')
        self.publish()
        with patch("start.start_watcher", return_value=None) as watcher:
            start.start()
            watcher.assert_called_once_with("study", start.STUDY_LOCK, "study-watch.mjs")
        self.open.assert_called_once()
        self.popen.assert_not_called()
        self.server.assert_not_called()

    def test_after_reboot_launch_the_server_and_three_workers_then_open_a_fresh_dashboard(self):
        self.host.side_effect = [False, True]
        self.server.return_value.connected = False
        self.publish()
        os.utime(start.STUDY / "Study.html", (1, 1))

        def launch(cmd, **opts):
            self.assertTrue(opts["creationflags"] & start.subprocess.CREATE_NO_WINDOW)
            self.assertEqual(opts["stdin"], start.subprocess.DEVNULL)
            self.assertEqual(Path(opts["stdout"].name).parent, start.LOGS)
            if "host" in cmd:
                self.assertEqual(opts["cwd"], start.PRACTICE)
            if "--train" in cmd:
                start.REPLAY_LOCK.write_text("94")
            elif "--watch" in cmd:
                start.STUDY_LOCK.write_text(json.dumps({"pid": 93}))
            return Mock(pid=94 if "--train" in cmd else 93, poll=Mock(return_value=None))

        def finish_study(_):
            self.open.assert_not_called()
            self.publish()

        self.popen.side_effect = launch
        with patch("start.sleep", side_effect=finish_study) as wait:
            start.start()
        wait.assert_called_once()
        self.server.assert_called_once_with()
        self.exclusive.assert_called_once_with("server")
        self.messages.assert_any_call("Waiting for you to open an RLBot-enabled game and host a LAN match.")
        self.assertEqual([call.args[0][1:] for call in self.popen.call_args_list], [
            ["-u", "run.py", "host"],
            [str(start.ROOT / "scripts" / "study-watch.mjs"), "--watch"],
            [str(start.ROOT / "scripts" / "practice-replays.mjs"), "--watch", "--train", "--bot-home", str(self.bot)],
        ])
        self.open.assert_called_once_with((start.STUDY / "Study.html").as_uri() + "#practice")
        self.assertEqual(start.BOT_FOLDER.read_text().strip(), str(self.bot))

    def test_repeated_click_reuses_workers_and_remembers_existing_replay_folder(self):
        self.processes.return_value = [SimpleNamespace(info={"name": "RLBotServer.exe"})]
        start.STUDY_LOCK.write_text('{"pid":21}')
        start.REPLAY_LOCK.write_text("22")
        self.publish()
        study = ["node.exe", "scripts/study-watch.mjs", "--watch"]
        replay = ["node.exe", "scripts/practice-replays.mjs", "--watch", "--train", "--bot-home", str(self.bot)]
        with patch("start.psutil.Process") as proc:
            proc.return_value.create_time.return_value = 0
            proc.return_value.name.return_value = "node.exe"
            proc.return_value.cmdline.side_effect = [study, replay]
            start.start()
        self.popen.assert_not_called()
        self.server.assert_called_once_with()
        self.open.assert_called_once()
        self.assertEqual(start.BOT_FOLDER.read_text().strip(), str(self.bot))
        (self.bot / "Norm.exe").unlink()
        self.assertEqual(start.bot_home(), self.bot)

    def test_reused_pid_after_reboot_only_clears_the_obsolete_receipt(self):
        start.REPLAY_LOCK.write_text("22")
        with patch("start.psutil.Process") as proc:
            proc.return_value.name.return_value = "unrelated.exe"
            proc.return_value.create_time.return_value = 0
            with self.assertRaises(RuntimeError):
                start.watcher(start.REPLAY_LOCK, "practice-replays.mjs")
            self.assertTrue(start.REPLAY_LOCK.exists())
            proc.return_value.create_time.return_value = start.REPLAY_LOCK.stat().st_mtime + 5
            self.assertIsNone(start.watcher(start.REPLAY_LOCK, "practice-replays.mjs"))
            self.assertFalse(start.REPLAY_LOCK.exists())
            proc.return_value.terminate.assert_not_called()

    def test_failed_server_does_not_start_a_host_or_prevent_other_work(self):
        self.server.side_effect = RuntimeError("server failed")
        start.STUDY_LOCK.write_text('{"pid":21}')
        self.publish()
        with patch("start.start_watcher", return_value=None) as watcher, self.assertRaisesRegex(RuntimeError, "server"):
            start.start()
        self.assertEqual(watcher.call_count, 2)
        self.popen.assert_not_called()
        self.open.assert_called_once()

    def test_preboot_receipt_can_be_cleaned_when_system_owns_the_old_pid(self):
        start.STUDY_LOCK.write_text('{"pid":4}')
        os.utime(start.STUDY_LOCK, (1, 1))
        self.publish()
        self.assertFalse(start.dashboard_ready(Mock(pid=71)))
        with patch("start.psutil.Process", side_effect=start.psutil.AccessDenied(4)) as proc:
            self.assertIsNone(start.watcher(start.STUDY_LOCK, "study-watch.mjs"))
            proc.assert_not_called()
        self.assertFalse(start.STUDY_LOCK.exists())

    def test_existing_bot_is_preferred_over_automatic_release_discovery(self):
        moved = self.home / "running bot"
        moved.mkdir()
        (moved / ".env").touch()
        self.processes.return_value = [SimpleNamespace(info={"name": "Norm.exe", "exe": str(moved / "Norm.exe")})]
        self.assertEqual(start.bot_home(), moved)
        self.processes.return_value = []
        self.assertEqual(start.bot_home(), moved)
