"""Start the local practice session without opening the game or creating a match."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep

import psutil

from local_server import ensure_local_server
from policy import LOCAL
from run import HOME, exclusive

PRACTICE = Path(__file__).resolve().parent
ROOT = PRACTICE.parent
STUDY = LOCAL / "Norm Replay Study"
LOGS = HOME / "logs"
BOT_FOLDER = HOME / "bot-home.txt"
STUDY_LOCK = STUDY / "running.json"
REPLAY_LOCK = HOME / "replays.pid"


def remember(folder):
    if not folder.is_absolute() or not (folder / ".env").is_file():
        return False
    BOT_FOLDER.write_text(str(folder) + "\n", encoding="utf-8")
    return True


def bot_home():
    """Save just a folder name. Only the replay reader needs the database settings."""
    candidates = []
    if os.environ.get("NORM_HOME"):
        candidates.append(Path(os.environ["NORM_HOME"]))
    for proc in psutil.process_iter(["name", "exe"]):
        if (proc.info["name"] or "").lower() == "norm.exe" and proc.info["exe"]:
            candidates.append(Path(proc.info["exe"]).parent)
    if BOT_FOLDER.is_file():
        candidates.append(Path(BOT_FOLDER.read_text("utf-8-sig").strip().strip('"')))
    # A sibling release can be found before the Discord bot starts after a reboot.
    for base in [Path.home() / "Desktop", *ROOT.parents]:
        folder = base / "NormRelease" / "NormJS"
        if (folder / "Norm.exe").is_file():
            candidates.append(folder)
    for folder in candidates:
        if remember(folder):
            return folder
    raise RuntimeError(f"Put the folder containing Norm's .env on one line in {BOT_FOLDER}.")


def watcher(lock, script):
    """An old receipt can refer to an unrelated process after reboot."""
    try:
        raw = lock.read_bytes()
        saved = lock.stat().st_mtime
    except FileNotFoundError:
        return None

    def discard_stale():
        if lock.stat().st_mtime != saved or lock.read_bytes() != raw:
            raise RuntimeError(f"The owner of {lock.name} changed during startup.")
        lock.unlink()

    # The PID may now belong to a protected system process. When the receipt
    # predates this boot, it is stale even if we cannot inspect that process.
    if saved < psutil.boot_time() - 5:
        return discard_stale()
    record = json.loads(raw)
    pid = record.get("pid") if isinstance(record, dict) else record
    if type(pid) is not int or pid <= 0:
        raise RuntimeError(f"Invalid watcher receipt in {lock.name}.")
    try:
        proc = psutil.Process(pid)
        if proc.create_time() > saved + 0.5:
            return discard_stale()
        if proc.name().lower() == "node.exe":
            args = proc.cmdline()
            if any(Path(arg).name == script for arg in args):
                return args
    except psutil.NoSuchProcess:
        return discard_stale()
    raise RuntimeError(f"Cannot verify the owner of {lock.name}.")


def host_running():
    # The host holds the first byte of this lock for its entire lifetime.
    try:
        with exclusive("host"):
            return False
    except RuntimeError:
        return True


def launch(name, command, cwd):
    print(f"Starting {name}...")
    with (LOGS / (name + ".log")).open("ab") as log:
        return subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW |
                                subprocess.CREATE_NEW_PROCESS_GROUP)


def start_lan():
    with exclusive("server"):
        server = ensure_local_server()
    print("RLBot server started." if server.started else "RLBot server verified.")
    if not server.connected:
        print("Waiting for you to open an RLBot-enabled game and host a LAN match.")
    if host_running():
        print("LAN watcher already running.")
        return None
    return launch("host", [sys.executable, "-u", "run.py", "host"], PRACTICE)


def start_watcher(name, lock, script, train=False):
    running = watcher(lock, script)
    if running:
        if "--watch" not in running or (train and "--train" not in running):
            raise RuntimeError(f"{name} is running without the requested training options.")
        if train and "--bot-home" in running:
            index = running.index("--bot-home") + 1
            if index < len(running):
                remember(Path(running[index]))
        print(f"{name} already running.")
        return None
    node = shutil.which("node.exe")
    if not node:
        raise RuntimeError("Node.js is missing from PATH.")
    args = [node, str(ROOT / "scripts" / script), "--watch"]
    if train:
        args.extend(["--train", "--bot-home", str(bot_home())])
    return launch(name, args, ROOT)


def dashboard_ready(child):
    try:
        # The watcher creates the lock before building its reader, then
        # writes the data files and publishes the complete page last.
        return ((not child or json.loads(STUDY_LOCK.read_bytes()).get("pid") == child.pid)
                and (STUDY / "Study.html").stat().st_mtime_ns >= STUDY_LOCK.stat().st_mtime_ns
                and (STUDY / "study-data.js").is_file() and (STUDY / "practice-data.js").is_file())
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def open_dashboard():
    page = STUDY / "Study.html"
    try:
        os.startfile(page.as_uri() + "#practice")
    except OSError:
        os.startfile(str(page))


def start(*, training_only=False):
    LOGS.mkdir(parents=True, exist_ok=True)
    errors = []
    pending = {}
    tasks = [
        ("host", start_lan),
        ("study", lambda: start_watcher("study", STUDY_LOCK, "study-watch.mjs")),
        ("training", lambda: start_watcher("training", REPLAY_LOCK, "practice-replays.mjs", train=True)),
    ]
    for name, task in tasks:
        if training_only and name != "training":
            continue
        try:
            child = task()
            if child or name == "study":
                pending[name] = child
        except (OSError, ValueError, RuntimeError, psutil.Error) as error:
            errors.append(f"{name} could not start. {error}")

    deadline = monotonic() + 180
    while pending and monotonic() < deadline:
        for name, child in list(pending.items()):
            if child and child.poll() is not None:
                errors.append(f"{name} exited during startup.")
            elif name == "study":
                if not dashboard_ready(child):
                    continue
                open_dashboard()
            elif name == "training":
                if not REPLAY_LOCK.is_file() or REPLAY_LOCK.read_text("utf-8").strip() != str(child.pid):
                    continue
                if training_only:
                    marker = REPLAY_LOCK.with_name("continuous.pid")
                    if not marker.is_file() or marker.read_text("utf-8").strip() != str(child.pid):
                        continue
            elif not host_running():
                continue
            del pending[name]
        if pending:
            sleep(0.25)
    errors.extend(f"{name} is still starting. Check its log before trying again." for name in pending)
    if errors:
        raise RuntimeError("\n".join(errors))
    print("Norm practice is running.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--training-only", action="store_true")
    options = parser.parse_args()
    try:
        with exclusive("launcher"):
            start(training_only=options.training_only)
    except (RuntimeError, OSError) as error:
        raise SystemExit(f"{error}\nLogs are in {LOGS}.")
