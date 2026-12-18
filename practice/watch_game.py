"""Show fresh Neural Norm attempts in a private, explicitly requested exhibition."""
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
from threading import Event, Thread
from time import monotonic

import psutil
from rlbot import flat
from rlbot.managers.match import MatchManager

from exhibition import connected_to_game, match, subscribe
from lan import game_log, LanLog, hosting
from local_server import GAME_PORT, ensure_server_process
from run import exclusive


LIMIT = 10
MENU = "Return to the Rocket League main menu and try again. You can preview here during a match."
OFFLINE = "Open Rocket League with the Play Rocket League with Norm shortcut in offline mode, then try again."
CHANGED = "The match or connection changed. Playback ended."


class Blocked(Exception):
    """Only these messages and fixed progress messages go to the dashboard."""


class WatchLog(LanLog):
    def _clear_room(self):
        super()._clear_room()
        self.world = self.load = None

    def _parse(self, raw):
        super()._parse(raw)
        line = raw.lower()
        if b"loadmap:" in line:
            arena, *flags = line.partition(b"loadmap:")[2].strip().split(b"?")
            self.load = self._identity, self._offset
            if b"listen" in flags or b"lan" in flags:
                return
            if arena == b"menu_main_p":
                self.world = "menu"
            # RLBot adds Playtest only when the kickoff countdown is enabled.
            elif (arena == b"stadium_p" and b"game=tagame.gameinfo_soccar_ta" in flags
                  and b"noreplay" in flags and any(b"unlimitedtime" in f[9:].split(b",")
                                                  for f in flags if f.startswith(b"gametags="))):
                self.world = "drill"
        elif b"matchtypeclass=" in line and b"matchtypeclass=(matchtype_offline_ta)" not in line:
            self.world = None

    def verify(self, game):
        room = self.current()
        if not self.practice_mode(game, GAME_PORT):
            raise Blocked(OFFLINE)
        if room or not self.world or hosting(game, self.port):
            raise Blocked(MENU)
        return self.world, self.load


def process(name):
    found = [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == name]
    if len(found) > 1:
        raise Blocked("Multiple instances are open. Close the extra instance and try again.")
    return found[0] if found else None


def steam_game():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
        root = Path(winreg.QueryValueEx(key, "SteamPath")[0])
    libraries = (root / "steamapps/libraryfolders.vdf").read_text("utf-8")
    for name in re.findall(r'"path"\s+"([^"]+)"', libraries):
        apps = Path(name.replace("\\\\", "\\")) / "steamapps"
        game = apps / "common/rocketleague/Binaries/Win64/RocketLeague.exe"
        if apps.drive and game.is_absolute() and (apps / "appmanifest_252950.acf").is_file() and game.is_file():
            return game
    raise Blocked(OFFLINE)


def launch_game():
    if not process("steam.exe"):
        raise Blocked("Start Steam and sign in, then try again.")
    try:
        exe = steam_game()
        if process("rocketleague.exe"):
            raise Blocked(MENU)
        # Same offline mod entry as the desktop launcher, without starting trainers.
        subprocess.Popen([str(exe), "-rlbot", f"RLBot_ControllerURL=127.0.0.1:{GAME_PORT}",
                          "RLBot_PacketSendRate=240", "-nomovie"], cwd=exe.parent,
                         env=dict(os.environ, SteamAppId="252950", SteamGameId="252950"),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as error:
        raise Blocked(OFFLINE) from error


def report(state, message, **details):
    print("WATCH " + json.dumps(dict(state=state, message=message, **details)), flush=True)


def ready(log, stop):
    game = process("rocketleague.exe")
    if game and log.verify(game)[0] != "menu":
        raise Blocked(MENU)
    if stop.is_set():
        return
    with exclusive("server"):
        server, status = ensure_server_process()
    if status.game_port != GAME_PORT:
        raise Blocked(OFFLINE)
    if not game and not stop.is_set():
        report("starting", "Opening Rocket League. Stay at the main menu.")
        launch_game()
        deadline = monotonic() + 120
        while not stop.wait(.3):
            game = game or process("rocketleague.exe")
            if game:
                log.current()
                if log.practice_mode(game, GAME_PORT) and log.load:
                    break
            if monotonic() >= deadline:
                raise Blocked(OFFLINE)
    if stop.is_set():
        return
    if log.verify(game)[0] != "menu":
        raise Blocked(MENU)
    deadline = monotonic() + 10
    while not connected_to_game(server, game):
        if stop.wait(.2):
            return
        if monotonic() >= deadline:
            raise Blocked(OFFLINE)
    return server, status.port, game


@contextmanager
def observer(port, *, monitor=False):
    manager = MatchManager()
    manager.latest = None
    try:
        if monitor:
            # A new subscription gets assigned IDs. Close it automatically on
            # another StartMatch so a stale config can never authorize playback.
            interface = manager.rlbot_interface
            interface.connection_timeout = 3
            interface.match_config_handlers.append(lambda cfg: setattr(manager, "latest", cfg))
            manager.connect_and_run(wants_match_communications=False, wants_ball_predictions=False,
                                    close_between_matches=True, background_thread=True,
                                    rlbot_server_ip="127.0.0.1", rlbot_server_port=port)
            interface.send_msg(flat.InitComplete())
        else:
            subscribe(manager, port)
        yield manager
    finally:
        if manager.rlbot_interface.is_connected:
            with suppress(OSError):
                manager.disconnect()


def request(manager, game, server, log, config, stop):
    # Never queue a request to launch later when a LAN room empties.
    menu = log.verify(game)
    if menu[0] != "menu":
        raise Blocked(MENU)
    if stop.wait(.2):
        return False
    previous = manager.packet
    if stop.wait(.4):
        return False
    packet = manager.packet
    if packet is not previous and packet and packet.match_info.match_phase not in (
            flat.MatchPhase.Inactive, flat.MatchPhase.Ended):
        raise Blocked(MENU)
    if (not manager.rlbot_interface.is_connected or not connected_to_game(server, game)
            or log.verify(game) != menu):
        raise Blocked(MENU)
    if stop.is_set():
        return False
    manager.start_match(config, wait_for_start=False, ensure_server_started=False)
    return True


def play(manager, game, server, log, world, first, session, stop, generate):
    from watch_bot import MIN_PLAY_TIME, owns_match, Playback
    size = first["size"]
    player = Playback(size, session)
    player.play(first)
    attempt = first
    number = 1
    passed = 0
    announced = False
    last_packet = None
    last_frame = 0
    started = monotonic()
    check_at = 0
    lost = False

    def connected():
        return (manager.rlbot_interface.is_connected and connected_to_game(server, game)
                and log.verify(game) == world)

    try:
        while not stop.wait(.004):
            now = monotonic()
            if not manager.rlbot_interface.is_connected or (now >= check_at and not connected()):
                lost = True
                raise Blocked(CHANGED)
            if now >= check_at:
                check_at = now + .25
            if now - started > 35:
                raise Blocked("Timed out waiting for the spectator match. Return to the main menu and try again.")
            packet = manager.packet
            if packet is None or packet is last_packet:
                continue
            last_packet = packet
            last_frame = now
            result = player.step(manager, manager.latest, packet)
            if result == "lost":
                lost = True
                raise Blocked(CHANGED)
            if result == "playing" and not announced:
                label = " (slow motion)" if attempt["duration"] < MIN_PLAY_TIME else ""
                progress = f"{passed} of {number - 1} passed." if number > 1 else "Follow Norm Watch in spectator view."
                report("playing", f"Attempt {number} of {LIMIT}{label}. {progress}",
                       attempts=number, generation=attempt["generation"])
                announced = True
            if result == "finished":
                passed += int(attempt["success"])
                outcome = "Completed" if attempt["success"] else "Missed"
                report("playing", f"{outcome} attempt {number} of {LIMIT}.", attempts=number,
                       generation=attempt["generation"], success=attempt["success"])
                if number == LIMIT or stop.wait(.5):
                    return passed
                number += 1
                attempt = generate()
                player.play(attempt)
                announced = False
                started = monotonic()
                check_at = 0
    finally:
        # Never stop the user's new match, even if they leave during a drill.
        try:
            if (not lost and last_packet is not None and connected() and monotonic() - last_frame < 1.5
                    and owns_match(manager.latest, manager.packet, size, session)):
                manager.stop_match()
        except (Blocked, OSError):
            pass


def watch(skill, size, stop):
    from neural_watch import attempt, SKILLS
    from watch_bot import configure
    if skill not in SKILLS or size not in (1, 2, 3) or (size == 1 and skill == "joint_pass"):
        raise Blocked("Select a supported drill and team size.")
    log = WatchLog(game_log())
    session = secrets.token_hex(12)
    config = configure(match(), size, session)

    def generate():
        try:
            return attempt(skill, size)
        except (OSError, RuntimeError, ValueError) as error:
            raise Blocked("Couldn’t create an attempt. Check Neural Norm’s saved model.") from error

    first = generate()
    setup = ready(log, stop)
    if not setup:
        return
    server, port, game = setup
    with observer(port) as launcher:
        if not request(launcher, game, server, log, config, stop):
            return
        report("starting", "Loading the offline spectator match…")
        deadline = monotonic() + 45
        while not stop.wait(.15):
            log.current()
            if log.world == "drill" and log.practice_mode(game, GAME_PORT):
                break
            if (log.load and log.world != "menu") or monotonic() >= deadline:
                raise Blocked("Couldn’t confirm the private arena. Return to the main menu and try again.")
        else:
            return
        world = log.verify(game)
        if world[0] != "drill":
            raise Blocked(CHANGED)
        with observer(port, monitor=True) as manager:
            return play(manager, game, server, log, world, first, session, stop, generate)


def main():
    stop = Event()

    def listen():
        try:
            os.read(sys.stdin.fileno(), 1)
        finally:
            stop.set()
    Thread(target=listen, daemon=True).start()
    try:
        with exclusive("watch-game"):
            passed = watch(sys.argv[1], int(sys.argv[2]), stop)
        result = "Playback stopped." if stop.is_set() else f"Norm passed {passed} of {LIMIT} attempts."
        report("stopped", result + " Return to the main menu to start another drill.")
    except Blocked as error:
        report("blocked", str(error))
    except Exception:
        report("error", "Couldn’t open a private spectator session. Check RLBot and try again from the main menu.")


if __name__ == "__main__":
    main()
