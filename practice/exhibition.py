"""Observe an existing LAN host or launch a standalone exhibition on request."""
from contextlib import suppress
import hashlib
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import NamedTuple
from unicodedata import normalize
from urllib.request import urlopen

import psutil
from rlbot import config, flat
from rlbot.managers import MatchManager

from lan import LanLog, game_log, hosting
from lan_stats import StatsObserver
from lan_teams import Teams, ready, seats
from match_live import enabled
from policy import HOME

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / ".local" / "RLBotServer.exe"
URL = "https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer.exe"
SHA256 = "ead8a7d0517ae79998dee6490c5955d3634cbc7d9281adaa5a1fb1e01e11a4d8"
PLAYING = (flat.MatchPhase.Countdown, flat.MatchPhase.Kickoff, flat.MatchPhase.Active)
STOP = HOME / "stop-host"
TEAMS = ("Blue", "Orange")
SPECTATOR_WAIT = 30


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
    if spawn:
        if host_team not in (0, 1) or bot_team not in (0, 1):
            raise ValueError("Verify both the local team and a free slot before joining.")
        return lan_match((bot_team,), host_team)
    game = config.load_match_config(ROOT / "rlbot.toml")
    if epic:
        game.launcher = flat.Launcher.Epic
    return game


def lan_match(teams, host_team=None, *, players=None):
    """One process launches all the independent clients for this configuration."""
    if (host_team not in (None, 0, 1) or any(team not in (0, 1) for team in teams)
            or any(teams.count(t) + (host_team == t) > 3 for t in (0, 1))):
        raise ValueError("Invalid LAN lineup.")
    game = config.load_match_config(ROOT / "rlbot.toml")
    game.launcher = flat.Launcher.NoLaunch
    game.existing_match_behavior = flat.ExistingMatchBehavior.ContinueAndSpawn
    if players is None:
        players = seats(teams)
    elif (tuple(p.team for p in players) != teams or
          any(not isinstance(p.variety, (flat.CustomBot, flat.PsyonixBot)) for p in players)):
        raise ValueError("Invalid LAN bot roster.")
    # RLBot supports one local human, last. Preserve their current side.
    # Remote peers are already in the LAN game and are never configured.
    if host_team is not None:
        players = [*players, flat.PlayerConfiguration(flat.Human(), host_team)]
    game.player_configurations = players
    return game


class Lineup(NamedTuple):
    host: int
    slot: int
    capacity: int
    players: tuple


def name_key(text):
    return normalize("NFC", text.strip()).casefold()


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
    local = [p for p in players if name_key(p.name) == name_key(host_name)]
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
            teams = tuple(team for _, _, team in lineup.players) + (lineup.slot,)
            if not ready(HOME, teams):
                return
            config = match(spawn=True, host_team=lineup.host, bot_team=lineup.slot)
            # Check again after reading the match configuration. A new guest,
            # team switch, filled slot or room change cancels this attempt.
            if confirm() != lineup:
                self.ready_since = self.lineup = None
                return
            self.requested, self.sent_at = True, now
            print(f"Adding Norm to {TEAMS[lineup.slot]} in a free slot.", flush=True)
            manager.start_match(config, wait_for_start=False, ensure_server_started=False)
            return config


class Change(NamedTuple):
    teams: tuple[int, ...]
    host: int | None


class FillPlan(NamedTuple):
    teams: tuple[int, ...]
    host: int | None
    humans: tuple[int, ...]
    size: int
    releasing: bool


class MatchFill:
    """Reconcile the selected Phase 2 bots against people already on the field."""

    def __init__(self, log, teams):
        self.lineup = teams
        self.guests = log.guest_joins
        self.reservations = {}
        self.guid = self.packet = self.choices = self.pending = None
        self.packet_at = self.sent_at = 0.
        self.active = False
        self.known_bots = set()

    def _arrivals(self, log, frame, now):
        # Count distinct connecting people, not login events. One player can
        # produce a delayed second login after their car is already present.
        self.guests, arrivals = log.arrivals(self.guests)
        for identity in arrivals:
            self.reservations[identity] = now + SPECTATOR_WAIT
        self.reservations = {key: end for key, end in self.reservations.items()
                             if now < end and (not key or key not in frame.player_ids)}

    def plan(self, log, frame, packet, configuration, now):
        self.active = False
        if packet is not self.packet:
            self.packet, self.packet_at = packet, now
        capacity = log.team_size
        if (not frame or frame.arena != log.arena or not log.bots_off
                or not isinstance(log.host_name, str) or not log.host_name.strip()
                or type(capacity) is not int or not 1 <= capacity <= 4):
            return
        if self.guid != frame.guid:
            self.guid = frame.guid
            self.choices = self.pending = None
            self.known_bots.clear()
        self._arrivals(log, frame, now)
        if now - self.packet_at > .35:
            packet = None
        if packet and packet.match_info.match_phase not in (*PLAYING, flat.MatchPhase.Paused):
            return

        # Only replace the lineup dispatched by this watcher or the preceding
        # single-Norm watcher. Bot aliases may differ between the two feeds.
        managed = self.lineup.owns(configuration)
        seats_now = [p for p in configuration.player_configurations
                     if not isinstance(p.variety, flat.Human)] if configuration else []
        if not managed and any(not isinstance(p.variety, flat.CustomBot)
                               or p.variety.agent_id != "norm/practice" for p in seats_now):
            return
        expected = {(p.player_id, p.team) for p in seats_now}
        occupants = frame.players
        ids = frame.player_ids or ("",)*len(occupants)
        if len(ids) != len(occupants):
            return
        rows = [(name_key(n), t, identity) for (n, t), identity in zip(occupants, ids)]
        local = name_key(log.host_name)
        if packet:
            humans = {(name_key(p.name), p.team) for p in packet.players if not p.is_bot}
            cars = [(p.player_id, p.team) for p in packet.players if p.is_bot]
            bots = [r for r in rows if r[:2] not in humans]
            # The roster can change one feed before the other. A verified
            # person must never be learned as an alias of a missing bot.
            if (len(packet.players) != len(rows) or len(humans)+len(bots) != len(rows)
                    or any(n == local or (identity and log.seated_guests((identity,))) for n, _, identity in bots)
                    or len(set(cars)) != len(cars) or not expected.issuperset(cars)
                    or sorted(t for _, t in cars) != sorted(t for _, t, _ in bots)):
                return
            self.known_bots = set(bots)
            self.active = bool(cars) and len(cars) == len(seats_now)
            if self.active and managed and self.choices is None:
                self.choices = self.lineup.choices
        else:
            # A missing configured car can suppress all packets. Recognize
            # only bots already seen on this map and positively verified people.
            bots = [r for r in rows if r in self.known_bots]
        people = [r for r in rows if r not in bots]
        if len({n for n, _, _ in people}) != len(people):
            return
        host = next((t for name, t, _ in people if name == local), None)
        visitors = tuple(identity for name, _, identity in people if name != local)
        if visitors and (not packet or host is None) and not log.seated_guests(visitors):
            return
        humans = tuple(t for _, t, _ in people)
        counts = tuple(humans.count(t) for t in (0, 1))
        if max(counts) > capacity:
            return
        size = min(3, capacity)
        # Leave a choice of either team until the connecting guest sits down.
        # Four-a-side rooms already have spare capacity beyond the model limit.
        target = min(size, max(0, capacity-len(self.reservations)))
        desired = tuple(max(0, target-n) for n in counts) if max(counts) <= size else (0, 0)
        present = tuple(sum(team == t for _, team, _ in bots) for t in (0, 1))
        configured = tuple(sum(p.team == t for p in seats_now) for t in (0, 1))
        # A human may already have taken a car's place. Reconcile the old
        # configuration too, even if that missing car stopped the packet feed.
        releasing = bool(bots) and any(configured[t] > desired[t] for t in (0, 1))
        if self.pending is not None:
            if self.pending == present == configured:
                self.pending = None
            elif self.pending == desired or now-self.sent_at < 1:
                return  # Old packets and a partially spawned fleet are not vacancies.
        if present == desired and (present == configured or not any(present)):
            return
        if not releasing or any(desired[t] > present[t] for t in (0, 1)):
            if not people and (self.reservations or frame.stable_seconds < SPECTATOR_WAIT):
                return
            if frame.stable_seconds < 1 or (packet and packet.match_info.match_phase not in PLAYING):
                return
            # If a departing host suppressed RLBot packets, the live Stats
            # roster can still prove every previously confirmed bot remains.
            if bots and not packet and (not managed or configured != present):
                return
        elif frame.stable_seconds < .2:
            return
        # Alternate sides for a balanced game. Never include a remote person
        # as a configured human. Only the local player's team is passed back.
        teams = tuple(t for i in range(size) for t in (0, 1) if i < desired[t])
        return FillPlan(teams, host, humans, size, releasing)

    def sent(self, teams):
        if self.choices is None and teams:
            self.choices = self.lineup.choices
        self.pending = tuple(teams.count(t) for t in (0, 1))
        self.sent_at = monotonic()
        self.active = False


class SelfPlay:
    """Only replace our own configuration. A human always ends self-play."""

    def __init__(self, log, teams=None):
        self.teams = teams
        self.guests = log.guest_joins
        self.guid = None
        self.pending = self.active = self.joining = False
        self.shrinking = False
        self.awaiting_side = False
        self.humans = self.reserved = 0
        self.wait_until = 0
        self.packet = None
        self.packet_at = 0

    def plan(self, log, frame, packet, configuration, now):
        if packet is not self.packet:
            self.packet, self.packet_at = packet, now
        size = log.team_size
        if (not frame or frame.arena != log.arena or type(size) is not int or not 1 <= size <= 4
                or not isinstance(log.host_name, str) or not log.host_name.strip()):
            return
        if self.guests != log.guest_joins:
            # The login check and the successful join can be flushed to disk
            # far apart. Only yield a seat for an arrival still off the field.
            if not frame.player_ids or not log.arrivals_seated(self.guests, frame.player_ids):
                self.wait_until = now + SPECTATOR_WAIT
                self.joining = True
                self.reserved = self.humans
            self.guests = log.guest_joins
        if now >= self.wait_until:
            self.joining = False
        if self.guid != frame.guid:
            self.guid = frame.guid
            self.pending = self.active = self.shrinking = self.awaiting_side = False
        # RLBot stops distributing packets when a configured car is absent.
        # Never count an old packet as evidence that a seat is still occupied.
        if now - self.packet_at > 0.35:
            packet = None
        configured = {}
        if configuration:
            managed = self.teams and self.teams.owns(configuration)
            for p in configuration.player_configurations:
                if isinstance(p.variety, flat.Human):
                    continue
                if not managed and (not isinstance(p.variety, flat.CustomBot)
                                    or p.variety.agent_id != "norm/practice"):
                    return
                configured[(p.variety.name, p.team)] = p.player_id
        occupants = frame.players
        if len({name_key(n) for n, _ in occupants}) != len(occupants):
            return
        # With a spectating host there is no local car to configure. Before
        # the first spawn RLBot can be silent, so cross-check every occupied
        # seat against this map's remote logins rather than guessing by name.
        host_seated = any(name_key(n) == name_key(log.host_name) for n, _ in occupants)
        guests_only = (not host_seated and 0 < len(occupants) == len(frame.player_ids)
                       and log.bots_off and not any(seat in configured for seat in occupants)
                       and log.verified_guests(frame.player_ids))
        other_bots = False
        own = 0
        if packet:
            if packet.match_info.match_phase not in (*PLAYING, flat.MatchPhase.Paused):
                return
            # RLBot identifies cars by assigned player ID and team. Display
            # names can change as players spawn. Never count a bot as a guest.
            expected = {(identity, team) for (_, team), identity in configured.items()}
            players = packet.players
            humans = {(name_key(p.name), p.team) for p in players if not p.is_bot}
            bots = [seat for seat in occupants if (name_key(seat[0]), seat[1]) not in humans]
            # Confirm all humans across both feeds. Bot aliases may differ
            # between feeds, but the number of cars on each side must agree.
            if (len(occupants) - len(bots) != len(humans)
                    or len(players) != len(occupants)
                    or any(sum(p.is_bot and p.team == team for p in players)
                           != sum(t == team for _, t in bots) for team in (0, 1))):
                return
            own = sum(p.is_bot and (p.player_id, p.team) in expected for p in players)
            other_bots = own != len(bots)
            if other_bots and not (self.active or self.pending or own > 1):
                return
        elif self.active or self.pending:
            # A missing bot can suppress the entire RLBot packet. Only allow
            # shrinking an existing fleet in this case, never filling vacancies.
            host = [seat for seat in occupants if name_key(seat[0]) == name_key(log.host_name)]
            if not self.joining and not host:
                return
            bots = [seat for seat in occupants if seat in configured and seat not in host]
            if any(seat not in bots and seat not in host for seat in occupants):
                # No bot flags are available. Release the fleet on confirmed
                # human activity, but don't infer a free slot or add a car.
                return Change((), host[0][1] if host else None) if frame.stable_seconds >= 0.2 else None
        elif occupants:
            # A freshly started server (or a previous game's missing car)
            # can withhold packets until its first configuration.
            if (not log.bots_off or frame.stable_seconds < 1
                    or not (self.awaiting_side or host_seated or guests_only)
                    or any(seat in configured for seat in occupants)):
                return
            bots = []
        else:
            bots = []
        if self.shrinking:
            if len(configured) > 1 or len(bots) > 1:
                return
            self.shrinking = False
        if own > 1:
            if not self.active:
                print(f"Confirmed {own} cars in spectator play.", flush=True)
            self.active = True
            self.pending = False
        people = [seat for seat in occupants if seat not in bots]
        self.humans = len(people)
        if self.awaiting_side and self.humans <= self.reserved and now < self.wait_until:
            return
        if people or (self.joining and not self.awaiting_side):
            if frame.stable_seconds < 0.2:
                return
            # During configuration handoff the server may still be reporting
            # the old roster. Do not issue competing requests.
            if self.pending and len(configured) < 2:
                return
            local = next((t for name, t in people if name_key(name) == name_key(log.host_name)), None)
            counts = [sum(team == t for _, team in people) for t in (0, 1)]
            if max(counts) > size:
                return
            side = 0 if counts[0] <= counts[1] else 1
            def can_join():
                return ready(HOME, tuple(team for _, team in people) + (side,))

            if self.active or self.pending:
                # Until a connecting peer picks a side either team must be
                # available. Rebalance once their choice is visible.
                keep = people and counts[side] < size and not other_bots and can_join()
                return Change((side,) if keep else (), local)
            if bots:
                if self.joining and self.humans <= self.reserved and sum(counts) == 2 * size - 1:
                    return Change((), local)
                return
            guest_ready = (guests_only and (not self.joining or self.humans > self.reserved)
                           and (not packet or packet.match_info.match_phase in PLAYING))
            if (people and counts[side] < size and frame.stable_seconds >= 1
                    and (self.awaiting_side or guest_ready or (not packet and local is not None and not self.joining))
                    and can_join()):
                return Change((side,), local)
            return
        if (other_bots or self.pending or self.active or now < self.wait_until
                or frame.stable_seconds < SPECTATOR_WAIT
                or (occupants and not packet)):
            return
        first = bots[0][1] if bots else 0
        # In a larger room leave spare seats open. The neural controller
        # observes at most two teammates and three opponents per car.
        teams = (first, 1 - first) * min(size, 3)
        if self.teams or ready(HOME, teams, self_play=True):
            return Change(teams, None)

    def sent(self, change):
        self.pending = len(change.teams) > 1
        self.shrinking = self.active or not change.teams
        self.awaiting_side = not change.teams and self.joining
        self.active = self.joining = False


def connected_to_game(server, game):
    """An idle server must not launch a new map on a later connection."""
    try:
        links = {(c.raddr, c.laddr) for c in server.net_connections(kind="tcp4")
                 if c.status == psutil.CONN_ESTABLISHED and c.laddr.ip == "127.0.0.1"}
        return any((c.laddr, c.raddr) in links and c.status == psutil.CONN_ESTABLISHED
                   for c in game.net_connections(kind="tcp4"))
    except (OSError, psutil.Error):
        return False


def subscribe(manager, port):
    # A local listener can disappear between the ownership check and connect.
    # Keep the watcher responsive instead of waiting the SDK's full two minutes.
    manager.rlbot_interface.connection_timeout = 3
    manager.connect_and_run(wants_match_communications=False, wants_ball_predictions=False,
                            close_between_matches=False, background_thread=True,
                            rlbot_server_ip="127.0.0.1", rlbot_server_port=port)
    manager.rlbot_interface.send_msg(flat.InitComplete())
    manager.initialized = True


class LanManager(MatchManager):
    """Keep the room observer open, refreshing assigned IDs after roster changes."""

    def __init__(self, port):
        super().__init__()
        self.port = port
        self.latest = self.refresh_at = None
        self.rlbot_interface.match_config_handlers.append(self.remember)

    def remember(self, cfg):
        self.latest = cfg

    @staticmethod
    def lineup(cfg):
        return tuple((p.team, type(p.variety), getattr(p.variety, "agent_id", None))
                     for p in cfg.player_configurations)

    def start_match(self, config, wait_for_start=False, ensure_server_started=False):
        super().start_match(config, wait_for_start=False, ensure_server_started=False)
        # The persistent observer can keep its initial configuration across
        # ContinueAndSpawn. Only a new subscription gets the assigned IDs.
        self.refresh_at = monotonic() + 0.5
        self.requested = self.lineup(config)
        self.retries = 3

    def configuration(self):
        if self.refresh_at is None or monotonic() < self.refresh_at:
            return self.latest
        self.retries -= 1
        self.refresh_at = monotonic() + 1 if self.retries else None
        observer = MatchManager()
        received = Event()
        result = None

        def capture(cfg):
            nonlocal result
            result = cfg
            received.set()

        observer.rlbot_interface.match_config_handlers.append(capture)
        try:
            subscribe(observer, self.port)
            if received.wait(0.5):
                self.remember(result)
                if self.lineup(result) == self.requested:
                    self.refresh_at = None
        except (OSError, psutil.Error):
            pass
        finally:
            if observer.rlbot_interface.is_connected:
                with suppress(OSError):
                    observer.disconnect()
        return self.latest


def same_roster(frame, packet, arena):
    """A cached packet from the previous map cannot confirm a car in this room."""
    if not frame or not packet or frame.arena != arena or frame.stable_seconds < .2:
        return False
    names = sorted((name_key(name), team) for name, team in frame.players)
    return names == sorted((name_key(p.name), p.team) for p in packet.players)


def watch_room(manager, game, log, configuration=lambda: None, server=None, teams=None):
    from local_server import GAME_PORT
    room = None
    session = None
    observer = None
    guid = None
    fill = bool(teams and teams.match)

    def confirm():
        if (STOP.exists() or not manager.rlbot_interface.is_connected or log.current() != room
                or not log.practice_mode(game, GAME_PORT) or log.guest_joins != guest_count
                or not hosting(game, log.port) or not connected_to_game(server, game)):
            return None
        current_packet, fresh = manager.packet, observer.current()
        if not same_roster(fresh, current_packet, log.arena) or fresh.guid != guid:
            return None
        return roster(current_packet, log.team_size, log.host_name)

    print("Connected to RLBot. Waiting for a local LAN Soccar host.", flush=True)
    try:
        while manager.rlbot_interface.is_connected and manager.rlbot_interface._running and not STOP.exists():
            if server is not None and not server.is_running():
                print("RLBot server exited. Waiting to reconnect.", flush=True)
                return
            current = log.current()
            if not log.practice_mode(game, GAME_PORT) or (teams and teams.match != enabled(HOME)):
                return
            if current != room:
                if observer:
                    observer.stop()
                if teams:
                    teams.observe(None, None, False, monotonic())
                room, session = current, LanSession() if current else None
                guid = None
                observer = StatsObserver(game, log.webport).start() if room else None
                practice = (MatchFill if fill else SelfPlay)(log, teams) if room else None
                print("LAN map detected." if room else "Waiting for LAN.", flush=True)
            if teams and not room:
                teams.heartbeat("connected")
            if session:
                cfg_now = configuration()
                now, packet, frame = monotonic(), manager.packet, observer.current()
                if frame and frame.arena == log.arena and frame.guid != guid:
                    # Rematches can change the match ID without loading another map.
                    if guid is not None:
                        session = LanSession()
                    guid = frame.guid
                guest_count = log.guest_joins
                change = practice.plan(log, frame, packet, cfg_now, now)
                if teams:
                    teams.observe(cfg_now, packet, practice.active and frame is not None
                                  and now - practice.packet_at <= .35, now)
                    teams.heartbeat("playing")
                if change and (fill or not (session.requested and len(change.teams) == 1
                                           and not (practice.active or practice.pending))):
                    sides = change.teams
                    filling = bool(sides) if fill else len(sides) > 1
                    players = None
                    if teams and filling:
                        options = dict(humans=change.humans, size=change.size, choices=practice.choices) if fill else {}
                        players = teams.prepare(sides, now, **options)
                    if fill and filling and players is None and change.releasing and teams.warning:
                        # Failure to load a replacement must not lock a human out.
                        sides, filling = (), False
                    elif teams and filling and players is None:
                        sleep(.12)
                        continue
                    cfg = lan_match(sides, change.host, players=players)
                    if (not STOP.exists() and manager.rlbot_interface.is_connected and log.current() == room
                            and log.practice_mode(game, GAME_PORT)
                            and log.guest_joins == guest_count
                            and hosting(game, log.port) and connected_to_game(server, game)
                            and (latest := observer.current())
                            and latest.guid == frame.guid and latest.players == frame.players
                            and latest.player_ids == frame.player_ids
                            and (not teams or not filling or teams.unchanged())
                            and practice.plan(log, latest, manager.packet, configuration(), monotonic()) == change):
                        if fill:
                            print(f"Setting LAN bots on Blue ({sides.count(0)}) and Orange ({sides.count(1)}).",
                                  flush=True)
                        elif len(sides) > 1:
                            names = [p.variety.name for p in cfg.player_configurations]
                            print(f"Starting spectator play with {', '.join(names)}.", flush=True)
                        elif change.teams:
                            print(f"Setting one Norm on {TEAMS[change.teams[0]]}.", flush=True)
                        else:
                            print("Clearing spectator bots for players.", flush=True)
                        manager.start_match(cfg, wait_for_start=False, ensure_server_started=False)
                        if teams:
                            teams.sent(cfg, filling)
                        if fill:
                            practice.sent(sides)
                        else:
                            practice.sent(change)
                            session = LanSession()
                            session.requested = bool(change.teams)
                elif not fill and not (practice.active or practice.pending or practice.shrinking or practice.awaiting_side):
                    if (same_roster(frame, packet, log.arena)
                            and (session.requested or hosting(game, log.port))):
                        sent = session.update(manager, packet, now, team_size=log.team_size,
                                              host_name=log.host_name, confirm=confirm)
                        if teams and sent is not None:
                            # A human match replaces any previous spectator lineup.
                            teams.sent(sent, False)
                    else:
                        session.last = session.ready_since = session.lineup = None
            sleep(0.12 if room else 0.5)
    finally:
        if observer:
            observer.stop()
        if teams:
            teams.observe(None, None, False, monotonic())


def follow_lan():
    """Recover the local server for an offline session. Never launch a game."""
    STOP.unlink(missing_ok=True)
    teams = Teams(HOME)
    try:
        _follow_lan(teams)
    finally:
        teams.heartbeat("stopped")


def _follow_lan(teams):
    from local_server import GAME_PORT, ensure_server_process
    from run import exclusive
    log = LanLog(game_log())
    poll = 1 if teams.match else 2
    blocked = None
    retry_at, delay = 0., 2
    print("Waiting for Rocket League and its local RLBot server.", flush=True)
    while not STOP.exists() and teams.match == enabled(HOME):
        teams.heartbeat("waiting")
        game = next((p for p in psutil.process_iter(["name"])
                     if (p.info["name"] or "").lower() == "rocketleague.exe"), None)
        if not game or monotonic() < retry_at:
            sleep(poll)
            continue
        # RLBot can silently turn ContinueAndSpawn into Restart if it cannot
        # verify the running game. A controller connection alone is insufficient.
        log.current()
        if not log.practice_mode(game, GAME_PORT):
            if blocked != game.pid:
                print("Waiting for Rocket League in offline RLBot mode. "
                      "Use Play Rocket League with Norm after closing the game.", flush=True)
                blocked = game.pid
            sleep(poll)
            continue
        blocked = None
        manager = None
        connected_at = None
        try:
            # Use the launcher's lock, checksum and listener checks. Never replace
            # a different server or use a stale port or roster after a restart.
            with exclusive("server"):
                if STOP.exists() or not log.practice_mode(game, GAME_PORT):
                    continue
                server, status = ensure_server_process()
            if status.started:
                print(f"Restored local RLBot server (PID {server.pid}).", flush=True)
            if status.game_port != GAME_PORT:
                raise RuntimeError("RLBot is listening on a different controller port.")
            if not status.connected or not connected_to_game(server, game):
                # The game needs a moment to reconnect to a fresh listener.
                if status.started:
                    print("Waiting for Rocket League to reconnect.", flush=True)
            else:
                manager = LanManager(status.port)
                subscribe(manager, status.port)
                connected_at = monotonic()
                watch_room(manager, game, log, manager.configuration, server, teams)
        except (OSError, RuntimeError, psutil.Error) as error:
            print(f"Waiting to reconnect to RLBot. {error}", flush=True)
        finally:
            if manager and manager.rlbot_interface.is_connected:
                with suppress(OSError):
                    manager.disconnect()
        if not STOP.exists():
            if connected_at is not None and monotonic() - connected_at >= 30:
                delay = 2
            retry_at = monotonic() + delay
            delay = min(30, 2 * delay)


def launch(*, host, epic):
    if host:
        return follow_lan()
    # Never take over a running game or another manager's server.
    if any((p.info["name"] or "").lower() in ("rocketleague.exe", "rlbotserver.exe")
           for p in psutil.process_iter(["name"])):
        raise RuntimeError("Rocket League or RLBot is already open. Left the running session alone.")
    if not ready(HOME, (0, 1)):
        raise RuntimeError("No usable 1v1 neural controller is available yet.")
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
