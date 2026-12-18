"""Windows command line for Norm's local practice car."""
import argparse
from contextlib import contextmanager
from secrets import randbits

from policy import HOME, MATCH, PROMOTED, TRAINING, Model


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


def status():
    from replay_prior import ReplayBook
    book = ReplayBook().data
    if book:
        print(f"Replay evidence | {book['library']:,} library games | {book['local']:,} study games")
        for size, mode in book["models"].items():
            m = mode["metrics"]
            print(f"  {size}v{size} | {m['decisions']:,} decisions, {m['movements']:,} movements | "
                  f"{len(mode['tactics'])} tactical and {len(mode['motion'])} movement contexts passed")
    for name, file in [("Simulation", TRAINING), ("Accepted simulation", PROMOTED), ("RLBot", MATCH)]:
        model = Model.load(file)
        c = model.counts
        print(f"{name} | {c['updates']:,} updates | {len(model.values)} situation/action pairs | "
              f"credited goals {c['scored']} for, {c['conceded']} against"
              + (f" | {c['drills']:,} drills" if file != MATCH else ""))
        if c["projected"] or c["comparisons"]:
            print(f"  Replay use | {c['projected']:,} motion estimates | "
                  f"{c['comparisons']:,} tactical comparisons | {c['adjustments']:,} choices changed")
        if file == MATCH:
            print(f"  Self-play | {c['self_play_goals']:,} goals across both teams")
            print(f"  Simulation use | {c['sim_comparisons']:,} comparisons | {c['sim_changes']:,} choices changed")
            print(f"  Timing use | {c['touch_uses']:,} ground intercepts | {c['read_uses']:,} closing estimates")
        else:
            for size, row in model.simulation_modes().items():
                if row["drills"]:
                    print(f"  {size}v{size} | {row['drills']:,} drills | {row['updates']:,} updates | "
                          f"{len(model.tuning.get(size, {}))} timing adjustments")
        if model.skills:
            def observations(prefix):
                return sum(row[0] + row[3] for k, row in model.skills.items() if k.startswith(prefix))
            print(f"  Shared samples | {observations('touch/'):,} ground approaches | "
                  f"{observations('read/'):,} other cars")
    print(f"Saved locally in {HOME}")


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
    training = commands.add_parser("train", help="Run simulated plays with no game or login.")
    training.add_argument("--episodes", type=int, default=1000)
    training.add_argument("--seed", type=int)
    training.add_argument("--workers", type=int, choices=range(1, 7), help="Simulation process limit (default automatic).")
    training.add_argument("--background", action="store_true", help="Yield CPU time to interactive apps on Windows.")
    args = parser.parse_args()
    if args.command == "train":
        if args.episodes <= 0:
            parser.error("--episodes must be positive")
        if args.background:
            import psutil
            if psutil.WINDOWS:
                psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        from train import train
        from workers import worker_limit
        with exclusive("training"):
            train(args.episodes, args.seed if args.seed is not None else randbits(63),
                  stop=HOME / "replays.stop" if args.background else None, background=args.background,
                  workers=args.workers or worker_limit(HOME / "neural" / "status.json" if args.background else None))
        status()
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
