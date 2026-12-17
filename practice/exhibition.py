"""Observe an existing LAN host or launch a standalone exhibition on request."""
from contextlib import suppress
import hashlib
from pathlib import Path
from time import monotonic, sleep
from urllib.request import urlopen

import psutil
from rlbot import config, flat
from rlbot.managers import MatchManager
from rlbot.utils.gateway import find_server_process

from lan import LanLog, game_log, hosting
from policy import HOME

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / ".local" / "RLBotServer.exe"
URL = "https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer.exe"
SHA256 = "ead8a7d0517ae79998dee6490c5955d3634cbc7d9281adaa5a1fb1e01e11a4d8"
PLAYING = (flat.MatchPhase.Countdown, flat.MatchPhase.Kickoff, flat.MatchPhase.Active)
STOP = HOME / "stop-host"


def verify_server(install=False):
    if not SERVER.is_file():
        if not install:
            raise RuntimeError("Missing RLBot server. Run npm run practice:setup.")
        with urlopen(URL, timeout=45) as response:
            data = response.read(6_000_000)
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise RuntimeError("RLBot server download failed its integrity check.")
        SERVER.parent.mkdir(parents=True, exist_ok=True)
        with SERVER.open("xb") as file:
            file.write(data)
    if hashlib.sha256(SERVER.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError("The local RLBot server does not match the pinned release.")


def match(*, epic=False, spawn=False, host_team=None):
    game = config.load_match_config(ROOT / "rlbot.toml")
    if epic:
        game.launcher = flat.Launcher.Epic
    if spawn:
        norm = game.player_configurations[0]
        game.launcher = flat.Launcher.NoLaunch
        game.existing_match_behavior = flat.ExistingMatchBehavior.ContinueAndSpawn
        game.player_configurations = [norm]
        if host_team is not None:
            # A bot-only lineup can put the local player into spectator mode.
            game.player_configurations = [norm, flat.PlayerConfiguration(flat.Human(), host_team)]
    return game


def can_add(packet):
    return (packet is not None and packet.match_info.match_phase in PLAYING
            and len(packet.balls) == 1 and len(packet.teams) == 2
            and len(packet.players) > 0 and all(not p.is_bot for p in packet.players))


def has_norm(packet):
    return any(p.team == 0 and p.is_bot and p.name == "Norm" for p in packet.players)


def wait_for(manager, check, seconds, failure):
    deadline = monotonic() + seconds
    while manager.rlbot_interface.is_connected and monotonic() < deadline:
        packet = manager.packet
        if packet and check(packet):
            return packet
        sleep(0.05)
    raise RuntimeError(failure)


class BlueSession:
    """Issue one spawn request per game, even if a goal or demo hides the car."""

    def __init__(self):
        self.last = None
        self.requested = self.confirmed = False
        self.ready_since = self.sent_at = None

    def update(self, manager, packet, now):
        if packet is None or self.last is packet:
            return
        old, self.last = self.last, packet
        info = packet.match_info
        # Room changes can suppress the final scoreboard. Require a real
        # time reset and fresh scoreline before treating that as a rematch.
        if (info.match_phase in (flat.MatchPhase.Ended, flat.MatchPhase.Inactive)
                or (old and info.seconds_elapsed + 1 < old.match_info.seconds_elapsed
                    and info.seconds_elapsed < 15 and len(packet.teams) == 2
                    and not any(t.score for t in packet.teams))):
            if self.requested:
                print("Waiting for the next match on Blue.", flush=True)
            self.requested = self.confirmed = False
            self.ready_since = self.sent_at = None
            return
        if has_norm(packet):
            if not self.confirmed:
                print("Confirmed Norm on Blue.", flush=True)
            self.requested = self.confirmed = True
        if self.requested:
            if not self.confirmed and self.sent_at is not None and now - self.sent_at >= 25:
                print("Blue slot unconfirmed. Waiting for the next match without duplicating Norm.", flush=True)
                self.sent_at = None
            return
        if (not can_add(packet) or not can_add(old)
                or info.frame_num <= old.match_info.frame_num
                or info.seconds_elapsed < old.match_info.seconds_elapsed):
            self.ready_since = None
            return
        if self.ready_since is None:
            self.ready_since = now
        elif now - self.ready_since >= 0.4:
            self.requested, self.sent_at = True, now
            team = packet.players[0].team if len(packet.players) == 1 else None
            print("Adding Norm to Blue.", flush=True)
            manager.start_match(match(spawn=True, host_team=team), wait_for_start=False,
                                ensure_server_started=False)


def watch_room(manager, game, log):
    room = None
    session = None
    print("Connected to RLBot. Waiting for a local LAN Soccar host.", flush=True)
    while manager.rlbot_interface.is_connected and manager.rlbot_interface._running and not STOP.exists():
        current = log.current()
        if current != room:
            room, session = current, BlueSession() if current else None
            print("LAN map detected." if room else "Waiting for LAN.", flush=True)
        if session and manager.packet is not None:
            if session.requested or hosting(game, log.port):
                session.update(manager, manager.packet, monotonic())
            else:
                session.last = session.ready_since = None
        sleep(0.12 if room else 0.5)


def follow_lan():
    """Subscribe to an existing local server. No boot, warm-up or menu commands."""
    STOP.unlink(missing_ok=True)
    log = LanLog(game_log())
    print("Waiting for Rocket League and its local RLBot server.", flush=True)
    while not STOP.exists():
        game = next((p for p in psutil.process_iter(["name"])
                     if (p.info["name"] or "").lower() == "rocketleague.exe"), None)
        server, port = find_server_process(SERVER.name) if game else (None, None)
        if not server:
            sleep(2)
            continue
        manager = MatchManager()
        try:
            manager.connect_and_run(wants_match_communications=False, wants_ball_predictions=False,
                                    close_between_matches=False, background_thread=True,
                                    rlbot_server_ip="127.0.0.1", rlbot_server_port=port)
            manager.rlbot_interface.send_msg(flat.InitComplete())
            manager.initialized = True
            watch_room(manager, game, log)
        except (OSError, psutil.Error) as error:
            print(f"Waiting to reconnect to RLBot. {error}", flush=True)
        finally:
            if manager.rlbot_interface.is_connected:
                with suppress(OSError):
                    manager.disconnect()
        if not STOP.exists():
            sleep(2)


def launch(*, host, epic):
    if host:
        return follow_lan()
    # Never take over a running game or another manager's server.
    if any((p.info["name"] or "").lower() in ("rocketleague.exe", "rlbotserver.exe")
           for p in psutil.process_iter(["name"])):
        raise RuntimeError("Rocket League or RLBot is already open. Left the running session alone.")
    verify_server()
    manager = MatchManager(SERVER)
    try:
        manager.start_match(match(epic=epic), wait_for_start=False)
        wait_for(manager, lambda p: p.match_info.match_phase in PLAYING, 150,
                 "No active match arrived from RLBot. Check the launcher and Rocket League.")
        wait_for(manager, has_norm, 25, "The host did not confirm a Blue bot named Norm.")
        print("The host confirmed a Blue car named Norm.", flush=True)
        while manager.rlbot_interface.is_connected:
            packet = manager.packet
            if packet and packet.match_info.match_phase in (flat.MatchPhase.Inactive, flat.MatchPhase.Ended):
                break
            sleep(0.25)
    finally:
        # Don't shut down a host's game or send an end-match command.
        if manager.rlbot_interface.is_connected:
            manager.disconnect()
