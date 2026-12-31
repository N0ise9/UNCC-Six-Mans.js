"""Windows command line for Norm's local practice car."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import time

from policy import HOME


@contextmanager
def exclusive(task):
    import msvcrt

    HOME.mkdir(parents=True, exist_ok=True)
    with (HOME / (task + ".lock")).open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f"Norm {task} is already running.") from error
        yield


def academy_complete(report):
    from academy_curriculum import DRIVING
    from academy_suite import ORDER, title

    if not isinstance(report, dict) or report.get("version") != 1:
        return False
    # The original lesson and shorter curricula may have ended at an
    # earlier checkpoint. Let the trainer carry them forward.
    course = report.get("curriculum")
    suite = report.get("suite")
    return (report.get("phase") == "mastered" and isinstance(suite, dict)
            and suite.get("finished") is True and suite.get("completed") == list(ORDER)
            and suite.get("active") == ORDER[-1] and report.get("skill") == title(ORDER[-1])
            and isinstance(course, dict)
            and type(course.get("level")) is int
            and len(DRIVING) <= course["level"] == course.get("levels"))


def match_status():
    folder = HOME / "match"
    print(f"Match training | {folder}")
    try:
        report = json.loads((folder / "status.json").read_bytes())
    except FileNotFoundError:
        print("No match report yet.")
        return
    print(f"Last report {report.get('updatedAt', 'unknown')} | {report.get('phase', 'unknown')} | "
          f"{report.get('device', 'unknown')} | generation {report.get('generation', 'pending')} | "
          f"frozen generation {report.get('approvedGeneration', 'pending')}")
    if stage := report.get("stage"):
        print(f"Stage {stage} | {report.get('stageName', '')}")
    totals = report.get("totals") or {}
    if "games" in totals:
        print(f"{totals['games']:,} training scrimmages | {totals.get('decisions', 0):,} decisions")
    if result := report.get("lastEvaluation"):
        print(result)


def status():
    league = HOME / "competitive"
    if (league / "enabled").is_file() and (league / "league/large.enabled").is_file():
        print(f"Autonomous League | {league / 'league'}")
        try:
            report = json.loads((league / "status.json").read_bytes())
        except FileNotFoundError:
            print("Waiting for the first large network report.")
            return
        current = report.get("architecture") or {}
        print(f"Last report {report.get('updatedAt', 'unknown')} | {report.get('phase', 'unknown')}")
        if report.get("error"):
            print(report["error"])
        if current.get("large"):
            update = current["offset"] + current["trained"]
            print(f"Learner {update:,} | champion {current['champion']:,} | {current['stage']}")
            print(f"Trained on {current['trained']:,} replays | {current['validation']:,} held out")
            if current["stage"] != "practice":
                print(f"Candidate {current['candidate']:,} | {current['games']}/{current['planned']} games")
        return
    if (HOME / "academy/enabled").is_file():
        folder = HOME / "academy"
        try:
            report = json.loads((folder / "status.json").read_bytes())
        except FileNotFoundError:
            print("No training report yet.")
            return
        print(f"Norm Academy | {report.get('skill', 'Ground driving')} | {folder}")
        if course := report.get("curriculum"):
            print(f"Level {course['level']} of {course['levels']} | {course['name']}")
        if suite := report.get("suite"):
            print(f"Skills completed {len(suite['completed'])}/{len(suite['lessons'])}")
        if reward := report.get("reward"):
            print(f"Average practice reward {100*reward['mean']:.2f}/100")
        print(f"Last report {report.get('updatedAt', 'unknown')} | {report.get('phase', 'unknown')} | "
              f"{report.get('gpu', 'unknown')} | generation {report.get('generation', 0):,} | "
              f"{report.get('steps', 0):,} optimizer updates")
        for field in ("baseline", "blind", "current", "best"):
            result = report.get(field)
            if result:
                print(f"{field.capitalize()} {result['passed']:,}/{result['total']:,}")
        for index, exam in enumerate(report.get("exams") or [], 1):
            print(f"Exam {index} {exam['passed']:,}/{exam['total']:,}")
        if (HOME / "match/enabled").is_file() and academy_complete(report):
            match_status()
            path = HOME / "competitive/status.json"
            if path.is_file():
                c = json.loads(path.read_bytes())
                if search := c.get("architecture"):
                    print(f"Architecture search | {c.get('phase')} | {search['stage']} | "
                          f"cycle {search['cycle']}, round {search['rung']} | "
                          f"champion {search['champion']:,}")
                    print(f"Trained on {search['trained']:,} games | "
                          f"{search['validation']:,} validation games | "
                          f"{search['games']}/{search['planned']} assessment games")
                    return
                if c.get("league") is True:
                    print(f"Autonomous League | {c.get('phase')} | update {c.get('updates', 0):,} | "
                          f"champion {c.get('championUpdate', 0):,}")
                    for size, rivals in c.get("modes", {}).items():
                        print(f"{size}v{size} | " + " | ".join(
                            f"{key} {row['games']:,} games" for key, row in rivals.items()))
                    return
                print(f"Competitive Academy | {c.get('phase')} | {c.get('active') or 'review'} | "
                      f"{c.get('updates', 0):,} updates | {c.get('attempts', 0):,} practice starts")
        return
    folder = HOME / "neural"
    print(f"Neural Norm | {folder}")
    try:
        report = json.loads((folder / "status.json").read_bytes())
    except FileNotFoundError:
        print("No training report yet.")
        return
    age = max(0, int(time.time() - report.get("updated", 0) / 1000))
    print(f"Last report {age:,} seconds ago | {report.get('phase', 'unknown')} | "
          f"{report.get('device', 'unknown')} | generation {report.get('generation', 0):,} | "
          f"{report.get('steps', 0):,} decisions")
    library = report.get("library") or {}
    print(f"Replay pass {library.get('pass', 1)} | {library.get('trained', 0):,} trained | "
          f"{library.get('held', 0):,} held out")
    assessment = report.get("assessment") or {}
    if assessment.get("generation"):
        print(f"Testing generation {assessment['generation']:,} | "
              f"{assessment.get('completed', 0)}/{assessment.get('total', 0)} games | "
              f"{assessment.get('skillTrials', 0)}/{assessment.get('skillTotal', 0)} skill trials")
    for size, generation in (report.get("champions") or {}).items():
        print(f"Approved for {size}v{size} | generation {generation:,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("play", help="Watch Norm play a local 1v1 against All-Star.").add_argument(
        "--epic", action="store_true")
    commands.add_parser("host", help="Wait for your own LAN matches and join an open team slot.")
    commands.add_parser("server", help="Start or reuse the local RLBot server without opening a game.")
    commands.add_parser("stop-host", help="Stop waiting for LAN matches without closing the game.")
    commands.add_parser("setup", help="Install the verified RLBot server locally.")
    commands.add_parser("status", help="Show saved training progress.")
    training = commands.add_parser("train", help="Run Neural Norm in RocketSim without starting a game.")
    training.add_argument("--episodes", type=int, help="Minimum completed episodes. Default is one generation.")
    training.add_argument("--workers", type=int, choices=range(1, 13), help="Override the local worker limit for this run.")
    training.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        if args.episodes is not None and args.episodes <= 0:
            parser.error("--episodes must be positive")
        root = Path(__file__).resolve().parent
        python = root / ".local" / "neural311" / "Scripts" / "python.exe"
        academy = (HOME / "academy/enabled").is_file()
        match = False
        if (HOME / "match/enabled").is_file():
            if not academy:
                parser.error("Match training requires Academy mode to remain enabled.")
            try:
                match = academy_complete(json.loads((HOME / "academy/status.json").read_bytes()))
            except FileNotFoundError:
                pass
        if match:
            if args.episodes:
                parser.error("Match training runs one generation. --episodes is unavailable.")
            name = "competitive" if (HOME / "competitive/enabled").is_file() else "match"
            if (HOME / name / "paused").exists():
                parser.error("Match training is paused. Use Start Norm Practice to resume.")
            if name == "competitive":
                if args.cpu:
                    parser.error("Autonomous League requires the CUDA simulator.")
                name = "league"
            command = [python, "-u", "-B", root / f"{name}_train.py"]
        elif academy:
            if args.episodes or args.workers or args.cpu:
                parser.error("The Academy runs one GPU generation. Legacy training options are unavailable.")
            if (HOME / "academy/paused").exists():
                parser.error("The Academy is paused. Use Start Norm Practice to resume.")
            raise SystemExit(subprocess.call([python, "-u", "-B", root / "academy_train.py"], cwd=root))
        else:
            command = [python, "-u", root / "neural_train.py"]
        if args.episodes:
            command.extend(("--episodes", str(args.episodes)))
        if args.workers:
            command.extend(("--workers", str(args.workers)))
        if args.cpu:
            command.append("--cpu")
        raise SystemExit(subprocess.call(command, cwd=root))
    elif args.command == "setup":
        from exhibition import verify_server
        verify_server(install=True)
        print("RLBot server verified. No game or server was launched.")
    elif args.command == "server":
        from local_server import ensure_local_server
        with exclusive("server"):
            server = ensure_local_server()
        print(f"RLBot server {'started' if server.started else 'ready'} on port {server.port}.")
        if not server.connected:
            print(f"Waiting for an RLBot-enabled game on controller port {server.game_port}.")
    elif args.command == "stop-host":
        from exhibition import STOP
        HOME.mkdir(parents=True, exist_ok=True)
        STOP.touch()
        print("Asked the LAN watcher to stop.")
    elif args.command == "host":
        from exhibition import launch
        with exclusive("host"):
            launch(host=True, epic=False)
    elif args.command == "play":
        from exhibition import launch
        launch(host=False, epic=args.epic)
    else:
        status()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Practice interrupted.")
    except (RuntimeError, ValueError, OSError) as err:
        raise SystemExit(str(err))
