"""Local RLBot match launcher. A LAN host explicitly adds one Blue bot."""
import hashlib
from pathlib import Path
from time import monotonic, sleep
from urllib.request import urlopen

import psutil
from rlbot import config, flat
from rlbot.managers import MatchManager

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / ".local" / "RLBotServer.exe"
URL = "https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer.exe"
SHA256 = "ead8a7d0517ae79998dee6490c5955d3634cbc7d9281adaa5a1fb1e01e11a4d8"
PLAYING = (flat.MatchPhase.Countdown, flat.MatchPhase.Kickoff, flat.MatchPhase.Active)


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


def match(*, epic=False, warmup=False, spawn=False):
    game = config.load_match_config(ROOT / "rlbot.toml")
    if epic:
        game.launcher = flat.Launcher.Epic
    norm, stock = game.player_configurations
    if spawn:
        game.launcher = flat.Launcher.NoLaunch
        game.existing_match_behavior = flat.ExistingMatchBehavior.ContinueAndSpawn
        game.player_configurations = [norm]
    elif warmup:
        # Start the host's RLBot session without training on the placeholder match.
        game.player_configurations = [flat.PlayerConfiguration(stock.variety, 0), stock]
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


def add_blue(manager):
    while True:
        print("Leave the warm-up for the main menu and host a LAN Soccar match with a free Blue slot.")
        if input("Once a human is on the field, press Enter to add Norm or type Q to cancel. ").strip():
            return False
        # Use new, advancing packets. RLBot can fall back to a new match if
        # ContinueAndSpawn is requested while the host is in the main menu.
        last = manager.packet
        sleep(0.12)
        current = manager.packet
        if not (can_add(last) and can_add(current)
                and current.match_info.frame_num > last.match_info.frame_num):
            print("Waiting for an active match with human players and no other bots. No changes made.")
            continue
        manager.start_match(match(spawn=True), wait_for_start=False, ensure_server_started=False)
        return True


def launch(*, host, epic):
    # Never take over a running game or another manager's server.
    if any((p.info["name"] or "").lower() in ("rocketleague.exe", "rlbotserver.exe")
           for p in psutil.process_iter(["name"])):
        raise RuntimeError("Rocket League or RLBot is already open. Left the running session alone.")
    verify_server()
    manager = MatchManager(SERVER)
    try:
        manager.start_match(match(epic=epic, warmup=host), wait_for_start=False)
        wait_for(manager, lambda p: p.match_info.match_phase in PLAYING, 150,
                 "No active match arrived from RLBot. Check the launcher and Rocket League.")
        if host and not add_blue(manager):
            return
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
