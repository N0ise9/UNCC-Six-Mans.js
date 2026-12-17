"""Observe an existing LAN host or launch a standalone exhibition on request."""
from contextlib import suppress
import hashlib
from pathlib import Path
from time import monotonic, sleep
from typing import NamedTuple
from unicodedata import normalize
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
TEAMS = ("Blue", "Orange")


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


def match(*, epic=False, spawn=False, host_team=None, bot_team=None):
    game = config.load_match_config(ROOT / "rlbot.toml")
    if epic:
        game.launcher = flat.Launcher.Epic
    if spawn:
        if host_team not in (0, 1) or bot_team not in (0, 1):
            raise ValueError("Verify both the local team and a free slot before joining.")
        norm = game.player_configurations[0]
        norm.team = bot_team
        game.launcher = flat.Launcher.NoLaunch
        game.existing_match_behavior = flat.ExistingMatchBehavior.ContinueAndSpawn
        # RLBot supports one local human, last in the configuration. Omitting
        # that slot sends the host to spectator. Remote peers remain LAN players.
        game.player_configurations = [norm, flat.PlayerConfiguration(flat.Human(), host_team)]
    return game


class Lineup(NamedTuple):
    host: int
    slot: int
    capacity: int
    players: tuple


def roster(packet, team_size, host_name):
    if (not packet or packet.match_info.match_phase not in PLAYING
            or len(packet.balls) != 1 or len(packet.teams) != 2
            or {t.team_index for t in packet.teams} != {0, 1}
            or type(team_size) is not int or not 1 <= team_size <= 4
            or not isinstance(host_name, str) or not host_name.strip()):
        return None
    players = packet.players
    if not players or any(p.is_bot or p.team not in (0, 1) or not p.name.strip() for p in players):
        return None
    counts = tuple(sum(p.team == t for p in players) for t in (0, 1))
    if max(counts) > team_size or min(counts) >= team_size:
        return None
    slot = 0 if counts[0] <= counts[1] else 1
    # The first player in a packet may be a guest. Never guess the host's
    # team, including when a guest is the only person who has joined so far.
    def name(text):
        return normalize("NFC", text.strip()).casefold()
    local = [p for p in players if name(p.name) == name(host_name)]
    if len(local) != 1:
        return None
    return Lineup(local[0].team, slot, team_size, tuple(sorted((p.player_id, p.name, p.team) for p in players)))


def has_norm(packet, team=None):
    return any(p.is_bot and p.name == "Norm" and (team is None or p.team == team) for p in packet.players)


def wait_for(manager, check, seconds, failure):
    deadline = monotonic() + seconds
    while manager.rlbot_interface.is_connected and monotonic() < deadline:
        packet = manager.packet
        if packet and check(packet):
            return packet
        sleep(0.05)
    raise RuntimeError(failure)


class LanSession:
    """Issue one spawn request per game, even if a goal or demo hides the car."""

    def __init__(self):
        self.last = None
        self.requested = self.confirmed = False
        self.ready_since = self.sent_at = None
        self.lineup = None

    def update(self, manager, packet, now, *, team_size, host_name, confirm):
        if packet is None:
            self.last = self.ready_since = self.lineup = None
            return
        if self.last is packet:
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
                print("Waiting for the next match.", flush=True)
            self.requested = self.confirmed = False
            self.ready_since = self.sent_at = None
            return
        if has_norm(packet):
            if not self.confirmed:
                print("Confirmed Norm on " + ("Blue" if has_norm(packet, 0) else "Orange") + ".", flush=True)
            self.requested = self.confirmed = True
        if self.requested:
            if not self.confirmed and self.sent_at is not None and now - self.sent_at >= 25:
                print("Slot unconfirmed. Waiting for the next match without duplicating Norm.", flush=True)
                self.sent_at = None
            return
        lineup = roster(packet, team_size, host_name)
        prior, self.lineup = self.lineup, lineup
        if (not lineup or not old or prior != lineup
                or info.frame_num <= old.match_info.frame_num
                or info.seconds_elapsed < old.match_info.seconds_elapsed):
            self.ready_since = None
            return
        if self.ready_since is None:
            self.ready_since = now
        elif now - self.ready_since >= 0.4:
            config = match(spawn=True, host_team=lineup.host, bot_team=lineup.slot)
            # Check again after reading the match configuration. A new guest,
            # team switch, filled slot or room change cancels this attempt.
            if confirm() != lineup:
                self.ready_since = self.lineup = None
                return
            self.requested, self.sent_at = True, now
            print(f"Adding Norm to {TEAMS[lineup.slot]} in a free slot.", flush=True)
            manager.start_match(config, wait_for_start=False, ensure_server_started=False)


def watch_room(manager, game, log):
    room = None
    session = None

    def confirm():
        if (STOP.exists() or not manager.rlbot_interface.is_connected or log.current() != room
                or not hosting(game, log.port)):
            return None
        return roster(manager.packet, log.team_size, log.host_name)

    print("Connected to RLBot. Waiting for a local LAN Soccar host.", flush=True)
    while manager.rlbot_interface.is_connected and manager.rlbot_interface._running and not STOP.exists():
        current = log.current()
        if current != room:
            room, session = current, LanSession() if current else None
            print("LAN map detected." if room else "Waiting for LAN.", flush=True)
        if session:
            if session.requested or hosting(game, log.port):
                session.update(manager, manager.packet, monotonic(), team_size=log.team_size,
                               host_name=log.host_name, confirm=confirm)
            else:
                session.last = session.ready_since = session.lineup = None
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
        wait_for(manager, lambda p: has_norm(p, 0), 25, "The host did not confirm a Blue bot named Norm.")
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
