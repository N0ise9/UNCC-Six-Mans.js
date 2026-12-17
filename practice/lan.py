"""Observe a local Rocket League LAN host. Never start a server or game."""
import ctypes
import re
from pathlib import Path

import psutil


def game_log() -> Path:
    docs = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, docs):
        raise RuntimeError("Could not locate the Windows Documents folder.")
    return Path(docs.value) / "My Games" / "Rocket League" / "TAGame" / "Logs" / "Launch.log"


class LanLog:
    """Game packets alone don't distinguish a hosted LAN game from an exhibition."""

    def __init__(self, path: Path):
        self.path = path
        self._identity = None
        self._offset = 0
        self._map = self._active = None
        self.port = 7777

    def current(self):
        try:
            stat = self.path.stat()
            identity = (stat.st_ino, stat.st_ctime_ns)
            if identity != self._identity or stat.st_size < self._offset:
                self._identity = identity
                self._offset = 0
                self._map = self._active = None
            if stat.st_size > self._offset:
                with self.path.open("rb") as file:
                    file.seek(self._offset)
                    for raw in file:
                        if not raw.endswith(b"\n"):
                            break  # finish the line on the next poll
                        self._offset += len(raw)
                        self._parse(raw.lower())
        except OSError:
            return None
        return self._active

    def _parse(self, line):
        if b"loadmap:" in line:
            self._map = self._active = None
            self.port = 7777
            flags = set(line.partition(b"loadmap:")[2].strip().split(b"?")[1:])
            if {b"game=tagame.gameinfo_soccar_ta", b"lan", b"listen"} <= flags:
                self._map = self._identity, self._offset
        elif b"matchtypeclass=" in line:
            self._active = self._map if b"matchtypeclass=(matchtype_lan_ta)" in line else None
        elif b"tcpnetdriver listening on port" in line:
            port = re.search(rb"listening on port (\d+)", line)
            if port:
                self.port = int(port[1])
        elif b"devnet: browse:" in line:
            self._map = self._active = None


def hosting(game, port):
    # The log is buffered and can still describe a room that has closed.
    try:
        return any(c.laddr.port == port for c in game.net_connections(kind="udp4"))
    except (psutil.Error, OSError):
        return False
