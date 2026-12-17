"""Windows command line for Norm's local practice car."""
import argparse
from contextlib import contextmanager
from secrets import randbits

from policy import HOME, MATCH, PROMOTED, TRAINING, Model


@contextmanager
def training_lock():
    import msvcrt

    HOME.mkdir(parents=True, exist_ok=True)
    with (HOME / "training.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another simulation is already training this model.") from error
        yield


def status():
    for name, file in [("Simulation", TRAINING), ("Accepted simulation", PROMOTED), ("RLBot", MATCH)]:
        model = Model.load(file)
        c = model.counts
        print(f"{name} | {c['updates']:,} updates | {len(model.values)} situation/action pairs | "
              f"credited goals {c['scored']} for, {c['conceded']} against"
              + (f" | {c['drills']:,} drills" if file != MATCH else ""))
    print(f"Saved locally in {HOME}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    for name, help_text in [("play", "Watch Norm play a local 1v1 against All-Star."),
                            ("host", "Prepare the host, then add Norm to Blue in your LAN game.")]:
        commands.add_parser(name, help=help_text).add_argument("--epic", action="store_true")
    commands.add_parser("setup", help="Install the verified RLBot server locally.")
    commands.add_parser("status", help="Show saved training progress.")
    training = commands.add_parser("train", help="Run simulated plays with no game or login.")
    training.add_argument("--episodes", type=int, default=1000)
    training.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "train":
        if args.episodes <= 0:
            parser.error("--episodes must be positive")
        from train import train
        with training_lock():
            train(args.episodes, args.seed if args.seed is not None else randbits(63))
        status()
    elif args.command == "setup":
        from exhibition import verify_server
        verify_server(install=True)
        print("RLBot server verified. No game or server was launched.")
    elif args.command in ("play", "host"):
        from exhibition import launch
        launch(host=args.command == "host", epic=args.epic)
    else:
        status()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Practice interrupted.")
    except (RuntimeError, ValueError, OSError) as err:
        raise SystemExit(str(err))
