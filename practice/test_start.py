import json
import os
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
        self.enterContext(patch.multiple(start, PRACTICE=root / "practice", ROOT=root, LOGS=self.home / "logs",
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
