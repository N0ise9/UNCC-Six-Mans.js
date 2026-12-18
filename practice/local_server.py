"""Start only the pinned RLBot server, without a match manager or game commands."""
from hashlib import sha256
from pathlib import Path
import socket
import subprocess
from time import monotonic, sleep
from typing import NamedTuple

import psutil
from rlbot.interface import RLBOT_SERVER_PORT

from exhibition import SERVER, SHA256, verify_server


GAME_PORT = 23233


class ServerStatus(NamedTuple):
    started: bool
    port: int
    game_port: int
    connected: bool


def _running():
    servers = [p for p in psutil.process_iter(["name"])
               if (p.info["name"] or "").lower() == SERVER.name.lower()]
    if len(servers) > 1:
        raise RuntimeError("Multiple RLBot servers are running. Left them unchanged.")
    if not servers:
        return None
    process = servers[0]
    if sha256(Path(process.exe()).read_bytes()).hexdigest() != SHA256:
        raise RuntimeError("The running RLBot server does not match the pinned release. Left it unchanged.")
    return process


def _free_port(port, *, client):
    # The v5 client listener is dual-stack. The game connects over IPv4 loopback.
    with socket.socket(socket.AF_INET6 if client else socket.AF_INET, socket.SOCK_STREAM) as sock:
        if client:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(("::" if client else "127.0.0.1", port))
        return sock.getsockname()[1]


def _start():
    verify_server()
    # A manually started game already expects a specific controller endpoint.
    # The watcher can instead discover a different client port from argv.
    try:
        _free_port(GAME_PORT, client=False)
    except OSError as err:
        raise RuntimeError(f"Rocket League controller port {GAME_PORT} is unavailable. No server started.") from err
    try:
        port = _free_port(RLBOT_SERVER_PORT, client=True)
    except OSError:
        port = _free_port(0, client=True)
    return subprocess.Popen(
        [str(SERVER), str(port), str(GAME_PORT)], cwd=SERVER.parent, shell=False, close_fds=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
    )


def _connected(sockets, game_port):
    peers = {c.raddr.port for c in sockets if c.status == psutil.CONN_ESTABLISHED and c.laddr.port == game_port
             and c.raddr and c.raddr.ip == "127.0.0.1"}
    if peers:
        for game in psutil.process_iter(["name"]):
            if (game.info["name"] or "").lower() == "rocketleague.exe":
                try:
                    if any(c.status == psutil.CONN_ESTABLISHED and c.laddr.port in peers
                           and c.raddr and c.raddr.ip == "127.0.0.1" and c.raddr.port == game_port
                           for c in game.net_connections(kind="tcp4")):
                        return True
                except psutil.Error:
                    pass
    return False


def _ready(process, started):
    # SDK-launched servers often only receive the first argument and select
    # their own game port. Read actual listeners instead of opening a session.
    args = process.cmdline()[1:]
    try:
        port = int(args[0]) if args else RLBOT_SERVER_PORT
        game_port = int(args[1]) if len(args) > 1 else None
    except ValueError as err:
        raise RuntimeError("Could not identify the running RLBot server's ports.") from err
    deadline = monotonic() + 6
    while monotonic() < deadline and process.is_running():
        sockets = process.net_connections(kind="tcp4")
        listeners = {c.laddr.port for c in sockets if c.status == psutil.CONN_LISTEN}
        if port in listeners and len(listeners) == 2:
            actual = (listeners - {port}).pop()
            if game_port is not None and game_port != actual:
                raise RuntimeError("The RLBot controller port does not match its launch settings.")
            return ServerStatus(started, port, actual, _connected(sockets, actual))
        sleep(0.1)
    raise RuntimeError("RLBot server did not establish both listeners. Check for a port conflict.")


def ensure_server_process() -> tuple[psutil.Process, ServerStatus]:
    """Return the verified process itself so the watcher can track its lifetime."""
    try:
        server = _running()
        started = server is None
        if started:
            server = psutil.Process(_start().pid)
        return server, _ready(server, started)
    except psutil.Error as err:
        raise RuntimeError("Could not verify RLBot server process and listener ownership.") from err


def ensure_local_server() -> ServerStatus:
    """Reuse a verified instance or wait for our hidden server to become ready."""
    return ensure_server_process()[1]
