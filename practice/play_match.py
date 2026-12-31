"""Start or stop Phase 2 LAN observation on request. Never create a match."""
import argparse
from datetime import datetime, timezone
import json
from time import monotonic, sleep

import psutil

from exhibition import STOP, connected_to_game, verify_server
from lan import LanLog, game_log
from lan_lineup import LineupError, catalog, resolve, selection
import local_server
from match_live import available
from policy import HOME
import start
import watch_game


INCOMPATIBLE = "Rocket League is already open outside offline RLBot mode. Close it first to play with Norm."


def _server():
    # Only inspect existing listeners. In particular, check must never call
    # ensure_local_server(), which could launch a server or bind a port.
    server = local_server._running()
    if server and local_server._ready(server, False).game_port != local_server.GAME_PORT:
        raise RuntimeError("RLBot is using a different controller port. Close that server first.")
    return server


def check():
    if not start.match_enabled():
        raise RuntimeError("Norm needs a completed Academy and Phase 2 enabled.")
    generation = available(HOME)
    if generation is None:
        # A spectator lineup without Norm needs no player snapshot. Require
        # two available local choices with at least one shared team size.
        try:
            choices = selection(HOME)
            if not all(code.startswith("b-") for code in choices):
                raise RuntimeError("No compatible Phase 2 player snapshot is available yet.")
            resolve(choices, catalog(HOME), {})
        except LineupError as error:
            raise RuntimeError(str(error)) from None
    verify_server()
    game = watch_game.process("rocketleague.exe")
    if game:
        log = LanLog(game_log())
        log.current()
        if not log.practice_mode(game, local_server.GAME_PORT):
            raise RuntimeError(INCOMPATIBLE)
    else:
        try:
            watch_game.steam_game()
        except (OSError, watch_game.Blocked) as error:
            raise RuntimeError("Cannot find Rocket League in the Steam libraries.") from error
    _server()
    return generation, game


def _watching(child, *, connected=False):
    # The legacy watcher holds the same lock. Require a fresh Phase 2
    # heartbeat before opening a game, including on a repeated start.
    if child is not None and child.poll() is not None:
        raise RuntimeError("The LAN watcher exited. Check host.log.")
    if STOP.exists() or not start.host_running():
        return False
    try:
        data = json.loads((HOME/"match/play-status.json").read_bytes())
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(data["updatedAt"])).total_seconds()
        pid = data["pid"]
        phases = ("connected", "playing") if connected else ("waiting", "connected", "playing")
        return (data["version"] == 1 and data["phase"] in phases
                and 0 <= age < 10 and type(pid) is int and pid > 0
                and (start.owns_report(child, data) if child is not None else psutil.pid_exists(pid)))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, psutil.Error):
        return False


def begin():
    deadline = monotonic() + 90
    generation, game = check()
    if not game and not watch_game.process("steam.exe"):
        raise RuntimeError("Start Steam and sign in before opening Rocket League.")
    start.LOGS.mkdir(parents=True, exist_ok=True)
    child = start.start_lan()
    ready_by = monotonic() + 12
    while not _watching(child):
        if monotonic() >= ready_by:
            raise RuntimeError("Phase 2 watcher did not become ready. Stop the LAN watcher and retry.")
        sleep(.25)
    server = _server()
    if not server:
        raise RuntimeError("The verified RLBot server stopped during startup.")
    log = LanLog(game_log())
    if not game:
        watch_game.launch_game()
    while monotonic() < deadline:
        if STOP.exists() or not start.host_running():
            raise RuntimeError("LAN watcher stopped during startup.")
        game = game or watch_game.process("rocketleague.exe")
        if game:
            if not game.is_running():
                raise RuntimeError("Rocket League closed before connecting to RLBot.")
            log.current()
            if (log.practice_mode(game, local_server.GAME_PORT) and connected_to_game(server, game)
                    and _watching(child, connected=True)):
                if generation is None:
                    print("Spectator lineup ready. Host LAN Soccar with bots off and spectate "
                          "with both teams empty for 30 seconds. Norm is unavailable for player matches.")
                else:
                    print(f"Phase 2 G{generation:,} ready. Host LAN Soccar with bots off. "
                          "When you or a guest join a team, Norm can fill one open slot. "
                          "For bot-only play, spectate with both teams empty for 30 seconds.")
                return
        sleep(.35)
    raise RuntimeError("Could not confirm the offline RLBot connection. Check Rocket League and host.log.")


def stop():
    # No game, match, server or trainer commands. Let the watcher exit its
    # own loop and release the lock, including if it is still starting.
    if (HOME/"host.lock").is_file() and start.host_running():
        deadline = monotonic() + 15
        STOP.touch()
        while start.host_running():
            if monotonic() >= deadline:
                raise RuntimeError("The LAN watcher is still stopping. Check host.log.")
            if not STOP.exists():
                STOP.touch()
            sleep(.25)
    print("LAN watcher stopped. Rocket League and training are unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "stop", "check"))
    command = parser.parse_args().command
    if command == "check":
        generation, _ = check()
        controller = "Spectator lineup" if generation is None else f"Phase 2 G{generation:,}"
        print(f"{controller}, Rocket League and RLBot verified.")
    elif command == "stop":
        stop()
    else:
        with start.exclusive("play-match"):
            begin()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, psutil.Error, watch_game.Blocked) as error:
        raise SystemExit(str(error))
