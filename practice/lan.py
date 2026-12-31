"""Observe a local Rocket League LAN host. Never start a server or game."""
import ctypes
import re
from pathlib import Path
from unicodedata import normalize
from urllib.parse import unquote_to_bytes

import psutil


_PRIMARY = re.compile(
    rb"^(?:\[[\d.]+\]\s*)?Party:\s+(?:HandleLocalPlayerLoginStatusChanged\s+)?"
    rb"PlayerName=(.*?)\s+PlayerID=(\S+)\s+LoginStatus=(\S+)\s+IsPrimary=(?:True|1)\s+IsInParty=\S+\s*$", re.I)
_LOGIN = re.compile(
    rb"^(?:\[[\d.]+\]\s*)?ListenServer:\s+(?:ListenServer_TA_\d+\s+)?"
    rb"AllowPlayerLogin\s+PlayerID=(\S+)\s+Options=(\?[^\r\n]+)", re.I)
_STATS = re.compile(rb"^(?:\[[\d.]+\]\s*)?statsapi:\s+packetsendrate=\([\d.]+\)\s+"
                    rb"port=\(\d+\)\s+webport=\((\d+)\)")
_GAME_MODE = re.compile(rb"^(?:\[[\d.]+\]\s*)?eac:\s+banticheatenabled=\((true|false)\)\s*$")
_GAME_ARGS = re.compile(rb"^(?:\[[\d.]+\]\s*)?init:\s+command line:\s+(.*)$")
_ACCOUNT = re.compile(r"(?:Steam\|7656119[0-9]{10}|Epic\|[0-9a-fA-F]{32})\|0")


def _team_size(flags):
    tags = [flag[9:] for flag in flags if flag.startswith(b"gametags=")]
    if len(tags) != 1:
        return None
    counts = [tag for tag in tags[0].split(b",") if tag.startswith(b"playercount")]
    if len(counts) == 1 and re.fullmatch(rb"playercount[2468]", counts[0]):
        return int(counts[0][-1:]) // 2
    return None


def _same_name(encoded, name):
    decoded = unquote_to_bytes(encoded.replace(b"+", b" ")).decode("utf-8")
    return normalize("NFC", decoded.strip()).casefold() == normalize("NFC", name.strip()).casefold()


def _guest_id(player_id):
    if len(player_id) <= 128 and re.fullmatch(rb"[A-Za-z0-9_]+\|[A-Za-z0-9_-]+(?:\|\d+)?", player_id):
        return player_id.decode("ascii")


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
        self._primary = None
        self.webport = None
        self.anti_cheat = self.controller = None
        self._modified = 0
        self._clear_room()

    def _clear_room(self):
        self._map = self._active = None
        self._team_size = self._host_name = None
        self._ambiguous = False
        self.arena = None
        self.bots_off = False
        self._guest_logins: list[str | None] = []
        self._pending_guest = None
        self.port = 7777

    @property
    def team_size(self) -> int | None:
        return self._team_size if self._active else None

    @property
    def host_name(self) -> str | None:
        return self._host_name if self._active and not self._ambiguous else None

    @property
    def guest_joins(self):
        return len(self._guest_logins)

    def verified_guests(self, player_ids: tuple[str, ...]) -> bool:
        """Every occupied seat must match a distinct remote login on this map."""
        return bool(self.host_name and player_ids and len(set(player_ids)) == len(player_ids)
                    and all(identity and (identity in self._guest_logins or identity == self._pending_guest)
                            for identity in player_ids))

    def seated_guests(self, player_ids: tuple[str, ...]) -> bool:
        """A live seat can precede even the start of its buffered login line."""
        if not self.host_name or not self._primary or not player_ids or len(set(player_ids)) != len(player_ids):
            return False
        local = self._primary[0].decode("ascii", "replace").casefold()
        # The local Stats API also lists bots with placeholder IDs. Only
        # accept complete platform accounts or this map's confirmed logins.
        return all(identity and identity.casefold() != local and
                   (self.verified_guests((identity,)) or _ACCOUNT.fullmatch(identity))
                   for identity in player_ids)

    def arrivals_seated(self, since: int, player_ids: tuple[str, ...]) -> bool:
        """A delayed second login for someone already playing needs no extra seat."""
        arrivals = self._guest_logins[since:]
        return bool(arrivals and all(identity and player_ids.count(identity) == 1 for identity in arrivals))

    def arrivals(self, since: int):
        """Include a complete ID from a buffered line exactly once."""
        count = self.guest_joins
        arrivals = self._guest_logins[since:]
        if self._pending_guest:
            if since <= count:
                arrivals.append(self._pending_guest)
            count += 1
        return count, arrivals

    def current(self):
        try:
            stat = self.path.stat()
            self._modified = stat.st_mtime
            identity = (stat.st_ino, stat.st_ctime_ns)
            if identity != self._identity or stat.st_size < self._offset:
                self._identity = identity
                self._offset = 0
                self._primary = None
                self.webport = None
                self.anti_cheat = self.controller = None
                self._clear_room()
            if stat.st_size > self._offset:
                with self.path.open("rb") as file:
                    file.seek(self._offset)
                    self._pending_guest = None
                    for raw in file:
                        if not raw.endswith(b"\n"):
                            # A buffered login can end halfway through the URL
                            # for minutes. The Options delimiter already closes
                            # the ID field. Only match it to an occupied seat,
                            # never count this fragment as another arrival.
                            if (self._active and self._primary and (login := _LOGIN.match(raw))
                                    and login[1] != self._primary[0] and login[2].lower().startswith(b"?name=")):
                                self._pending_guest = _guest_id(login[1])
                            break  # finish the line on the next poll
                        self._offset += len(raw)
                        self._parse(raw)
        except OSError:
            self.anti_cheat = self.controller = None
            self._identity = None
            self._clear_room()
            return None
        return self._active

    def practice_mode(self, game, port):
        """Require this game's own offline launch confirmation before any spawn."""
        try:
            return (self.anti_cheat is False and self.controller == port
                    and self._modified >= game.create_time() - 2 and game.is_running())
        except (OSError, psutil.Error):
            return False

    def _parse(self, raw):
        line = raw.lower()
        if b"banticheatenabled" in line and (mode := _GAME_MODE.match(line)):
            self.anti_cheat = mode[1] == b"true"
        elif b"command line:" in line and (args := _GAME_ARGS.match(line)):
            flags = args[1].split()
            controllers = [f for f in flags if f.startswith(b"rlbot_controllerurl=")]
            self.controller = None
            if b"-rlbot" in flags and len(controllers) == 1:
                endpoint = re.fullmatch(rb"rlbot_controllerurl=127\.0\.0\.1:(\d{1,5})", controllers[0])
                if endpoint:
                    self.controller = int(endpoint[1])
        elif b"statsapi:" in line and (stats := _STATS.match(line)):
            self.webport = int(stats[1])
        elif b"party:" in line and (primary := _PRIMARY.match(raw)):
            name, player_id, status = primary.groups()
            local = (player_id, name) if status.lower() == b"ls_loggedin" and name.strip() else None
            if local != self._primary:
                self._primary = local
                self._host_name = None
                self._guest_logins.clear()
                self._pending_guest = None
        elif b"loadmap:" in line:
            self._clear_room()
            arena, *flags = line.partition(b"loadmap:")[2].strip().split(b"?")
            if {b"game=tagame.gameinfo_soccar_ta", b"lan", b"listen"} <= set(flags):
                self._map = self._identity, self._offset
                self.arena = arena.split(b"/")[-1].decode("ascii", "replace")
                self._team_size = _team_size(flags)
                self.bots_off = any(b"botsnone" in f[9:].split(b",") for f in flags if f.startswith(b"gametags="))
        elif self._map and self._primary and b"allowplayerlogin" in line and (login := _LOGIN.match(raw)):
            # Remote clients can also include Game, but their options start
            # with Name. Verify the primary account for this map independently.
            player_id, options = login.groups()
            args = options.split(b"?")[1:]
            names = [arg[5:] for arg in args if arg.lower().startswith(b"name=")]
            try:
                name = self._primary[1].decode("utf-8")
                if player_id != self._primary[0]:
                    self._guest_logins.append(None)
                    # The packet may suffix a duplicate name or show only the
                    # visitor's car while the host is still picking a team.
                    if any(_same_name(value, name) for value in names):
                        self._ambiguous = True
                    # One connection may produce several login lines. Keep
                    # identities only in memory, never infer occupied seats
                    # from the number of logins.
                    elif len(names) == 1 and names[0]:
                        self._guest_logins[-1] = _guest_id(player_id)
                    return
                if args[0].lower() != b"game=tagame.gameinfo_soccar_ta":
                    return
                self._host_name = None
                if not names or (len(names) == 1 and _same_name(names[0], name)):
                    self._host_name = name
            except UnicodeDecodeError:
                return
        elif b"matchtypeclass=" in line:
            self._active = self._map if b"matchtypeclass=(matchtype_lan_ta)" in line else None
        elif b"tcpnetdriver listening on port" in line:
            port = re.search(rb"listening on port (\d+)", line)
            if port:
                self.port = int(port[1])
        elif b"devnet: browse:" in line:
            self._clear_room()


def hosting(game, port):
    # The log is buffered and can still describe a room that has closed.
    try:
        return any(c.laddr.port == port for c in game.net_connections(kind="udp4"))
    except (psutil.Error, OSError):
        return False
