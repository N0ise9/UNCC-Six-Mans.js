"""Read only current LAN occupancy from Rocket League's local Stats API."""
from base64 import b64encode
from dataclasses import dataclass, field
from hashlib import sha1
from http.client import HTTPException, parse_headers
import json
import os
import re
import socket
from threading import Event, Thread
from time import monotonic

import psutil


_LOOPBACK = "127.0.0.1"
_MAX_GAP = 0.25
_MAX_PACKET = 256 * 1024
_RESET = {"MatchInitialized", "MatchCreated", "MatchDestroyed", "MatchEnded", "PlayerJoined",
          "PlayerLeft", "PlayerChangedTeam", "GoalReplayStart", "GoalReplayEnd", "MatchPaused",
          "MatchUnpaused", "ReplayStart", "ReplayEnd"}


@dataclass(frozen=True, slots=True)
class StatsFrame:
    guid: str
    arena: str
    players: tuple[tuple[str, int], ...]
    at: float
    stable_seconds: float
    player_ids: tuple[str, ...] = field(default=(), repr=False)

    @property
    def empty_seconds(self):
        return 0.0 if self.players else self.stable_seconds


def _team(row):
    side = row["TeamNum"]
    if type(side) is not int or side not in (0, 1):
        raise ValueError
    return side


def _occupancy(data):
    game, guid, players = data["Game"], data["MatchGuid"], data["Players"]
    arena, teams = game["Arena"], game["Teams"]
    if (not re.fullmatch(r"[A-Fa-f0-9]{32}", guid) or not int(guid, 16)
            or not re.fullmatch(r"[a-zA-Z0-9_]{1,128}", arena)
            or game["bReplay"] is not False or game["bHasWinner"] is not False or game.get("bPaused")
            or not isinstance(teams, list) or len(teams) != 2 or {_team(t) for t in teams} != {0, 1}
            or not isinstance(players, list) or len(players) > 8):
        raise ValueError
    # Do not filter out players without cars, identifiers or bot flags. A
    # malformed or incomplete roster must never be mistaken for an empty one.
    roster = []
    for player in players:
        name = player["Name"]
        if not isinstance(name, str) or not name.strip() or len(name) > 128:
            raise ValueError
        identity = player.get("PrimaryId")
        roster.append((name, _team(player), identity if isinstance(identity, str) and len(identity) <= 128 else ""))
    roster.sort()
    return (guid, arena.lower(), tuple((n, t) for n, t, _ in roster),
            tuple(identity for _, _, identity in roster))


def _owned(game, port, peer=None):
    # Check both the listener and the accepted connection before sending
    # anything. A recycled PID or port cannot authenticate another process.
    if not game.is_running() or game.name().lower() != "rocketleague.exe":
        return False
    for conn in game.net_connections(kind="tcp4"):
        if not conn.laddr or conn.laddr.port != port or conn.laddr.ip not in (_LOOPBACK, "0.0.0.0"):
            continue
        if peer is None and conn.status == psutil.CONN_LISTEN:
            return True
        if peer and conn.status == psutil.CONN_ESTABLISHED and conn.raddr == peer:
            return True
    return False


def _messages(sock, stream, port):
    # Match Companion's WebSocket handshake. No gameplay commands are sent.
    key = b64encode(os.urandom(16)).decode("ascii")
    sock.sendall((f"GET / HTTP/1.1\r\nHost: {_LOOPBACK}:{port}\r\nUpgrade: websocket\r\n"
                  f"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n").encode())
    if stream.readline(512).split()[:2] != [b"HTTP/1.1", b"101"]:
        raise ValueError
    headers = parse_headers(stream)
    token = sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()
    if (headers.get("Upgrade", "").lower() != "websocket" or headers.get("Connection", "").lower() != "upgrade"
            or headers.get("Sec-WebSocket-Accept") != b64encode(token).decode("ascii")
            or "Sec-WebSocket-Extensions" in headers or "Sec-WebSocket-Protocol" in headers):
        raise ValueError

    def read(size):
        raw = stream.read(size)
        if len(raw) != size:
            raise EOFError
        return raw

    parts = bytearray()
    while True:
        header, size = read(2)
        opcode, final = header & 15, header & 128
        if header & 112 or size & 128 or (opcode >= 8 and (not final or size > 125)):
            raise ValueError
        if size >= 126:
            size = int.from_bytes(read(2 if size == 126 else 8), "big")
        if size > _MAX_PACKET - len(parts):
            raise ValueError
        data = read(size)
        if opcode == 8:
            return
        if opcode == 9:  # protocol ping, masked pong
            mask = os.urandom(4)
            sock.sendall(bytes((138, size)) + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))
        elif opcode != 10:
            if opcode != (0 if parts else 1):
                raise ValueError
            parts.extend(data)
            if final:
                yield parts
                parts = bytearray()


class StatsObserver:
    """One observer per verified LAN room. Never infer occupancy from silence."""

    def __init__(self, game, webport):
        self.game = game
        self.webport = webport
        self._stop = Event()
        self._thread = Thread(target=self._run, name="Norm LAN occupancy", daemon=True)
        self._latest = self._socket = None

    def start(self):
        if type(self.webport) is int and 1024 <= self.webport <= 65535:
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        sock = self._socket
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._latest = None

    def current(self) -> StatsFrame | None:
        frame = self._latest
        if frame and not self._stop.is_set() and 0 <= monotonic() - frame.at <= _MAX_GAP:
            return frame
        return None

    def _observe(self, raw, at):
        try:
            message = json.loads(raw)
            kind = message["Event"]
            if kind != "UpdateState":
                if kind in _RESET:
                    self._latest = None
                return
            data = message["Data"]
            guid, arena, players, player_ids = _occupancy(json.loads(data) if isinstance(data, str) else data)
        except (ValueError, TypeError, KeyError, RecursionError):
            self._latest = None
            return
        previous = self._latest
        stable = 0.0
        if (previous and previous.guid == guid and previous.arena == arena and previous.players == players
                and previous.player_ids == player_ids and 0 <= at - previous.at <= _MAX_GAP):
            stable = previous.stable_seconds + (at - previous.at)
        self._latest = StatsFrame(guid, arena, players, at, stable, player_ids)

    def _run(self):
        while not self._stop.is_set():
            try:
                if not _owned(self.game, self.webport):
                    raise OSError
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    self._socket = sock
                    sock.settimeout(1)
                    sock.connect((_LOOPBACK, self.webport))
                    if not _owned(self.game, self.webport, sock.getsockname()) or self._stop.is_set():
                        raise OSError
                    with sock.makefile("rb") as stream:
                        for raw in _messages(sock, stream, self.webport):
                            if self._stop.is_set():
                                break
                            self._observe(raw, monotonic())
            except (psutil.Error, OSError, HTTPException, ValueError, EOFError):
                pass
            finally:
                self._latest = self._socket = None
            self._stop.wait(1)
