"""Play a RocketSim attempt only inside its dedicated local RLBot exhibition.

The host owns the connection, launch checks and lifetime. This module never
starts or stops a match and never sends controller inputs to a player.
"""
from bisect import bisect_right
from math import isfinite, pi, remainder, tau
import re

from rlbot import flat


MIN_PLAY_TIME = 1.5
LEAD_IN = .55
END_HOLD = .45


def _lineup(size, session):
    if (type(size) is not int or size not in (1, 2, 3) or not isinstance(session, str)
            or not re.fullmatch(r"[0-9a-fA-F]{16,64}", session)):
        raise ValueError("Expected a watch session and 1 to 3 cars per team.")
    return (f"Norm Watch {session[:6].upper()}", "Rival 1", "Ally 1", "Rival 2",
            "Ally 2", "Rival 3")[:2 * size]


def configure(game, size, session):
    """Prepare a new spectator-only match, without any agent processes."""
    names = _lineup(size, session)
    game.launcher = flat.Launcher.NoLaunch
    game.existing_match_behavior = flat.ExistingMatchBehavior.Restart
    game.auto_start_agents = game.wait_for_agents = False
    game.freeplay = game.auto_save_replay = False
    game.skip_replays = game.instant_start = game.enable_state_setting = True
    game.game_mode = flat.GameMode.Soccar
    game.game_map_upk = "Stadium_P"
    game.performance_monitor = flat.PerformanceMonitor.NeverShow
    game.mutators = flat.MutatorSettings(match_length=flat.MatchLengthMutator.Unlimited)
    game.script_configurations = []
    game.player_configurations = [
        flat.PlayerConfiguration(flat.CustomBot(name=name, agent_id=f"norm/watch-{session}"), team=i % 2)
        for i, name in enumerate(names)
    ]
    return game


def owns_config(config, size, session):
    """Validate the server's match settings, independently of packet arrival."""
    try:
        names = _lineup(size, session)
    except ValueError:
        return False
    if (not isinstance(config, flat.MatchConfiguration) or not config.enable_state_setting
            or config.freeplay or config.auto_start_agents or config.wait_for_agents
            or config.script_configurations or config.auto_save_replay
            or config.launcher != flat.Launcher.NoLaunch
            or config.existing_match_behavior != flat.ExistingMatchBehavior.Restart
            or config.game_mode != flat.GameMode.Soccar or config.game_map_upk != "Stadium_P"
            or len(config.player_configurations) != len(names)):
        return False
    for i, player in enumerate(config.player_configurations):
        bot = player.variety
        if (not isinstance(bot, flat.CustomBot) or bot.run_command or bot.name != names[i]
                or bot.agent_id != f"norm/watch-{session}" or player.team != i % 2):
            return False
    return True


def _slots(config, packet, size, session):
    """Map live packet indices to trace slots using server-assigned player IDs."""
    if (not owns_config(config, size, session) or not isinstance(packet, flat.GamePacket)
            or not packet.match_info or packet.match_info.match_phase in
            (flat.MatchPhase.Inactive, flat.MatchPhase.Ended)
            or len(packet.teams) != 2 or {t.team_index for t in packet.teams} != {0, 1}
            or len(packet.players) != size * 2 or len(packet.balls) > 1):
        return None
    expected = {p.player_id: (i, p.team, p.variety.name) for i, p in enumerate(config.player_configurations)}
    slots = []
    for player in packet.players:
        entry = expected.pop(player.player_id, None)
        if not player.is_bot or entry is None or (player.team, player.name) != entry[1:]:
            return None
        slots.append(entry[0])
    return slots


def owns_match(config, packet, size, session):
    """Require both the private configuration and the full live bot roster."""
    return _slots(config, packet, size, session) is not None


def _validate(attempt, size):
    """Reject a partial or nonfinite trace before applying its first state."""
    try:
        frames = attempt["frames"]
        times = [frame["t"] for frame in frames]
        if (attempt["size"] != size or len(times) < 2 or times[0] != 0
                or not all(a < b <= 60 for a, b in zip(times, times[1:]))):
            raise ValueError
        for frame in frames:
            if len(frame["cars"]) != 2 * size or any(not 0 <= car["boost"] <= 100 for car in frame["cars"]):
                raise ValueError
            for body in (frame["ball"], *frame["cars"]):
                for key in ("p", "v", "w", "r"):
                    if len(body[key]) != 3 or any(not -20000 < n < 20000 for n in body[key]):
                        raise ValueError
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("Invalid watch attempt for this exhibition.") from exc
    return frames, times


def _physics(a, b, fraction, speed):
    # Never draw a car flying across the pitch when it respawns.
    if a.get("demolished") != b.get("demolished"):
        fraction = 1. if fraction == 1 else 0.

    def vector(key, scale=1):
        return flat.Vector3Partial(*((x + fraction * (y - x)) * scale for x, y in zip(a[key], b[key])))

    # Use the shorter rotation across +/- pi. When crossing vertical, the
    # same orientation can be encoded with yaw and roll shifted by pi.
    p, y, r = a["r"]
    pitch, yaw, roll = b["r"]
    if abs(remainder(yaw - y, tau)) > pi / 2 and abs(remainder(roll - r, tau)) > pi / 2:
        pitch, yaw, roll = pi - pitch, yaw + pi, roll + pi
    rotation = flat.RotatorPartial(*(x + fraction * remainder(v - x, tau)
                                     for x, v in zip((p, y, r), (pitch, yaw, roll))))
    return flat.DesiredPhysics(vector("p"), rotation, vector("v", speed), vector("w", speed))


class Playback:
    """One session may play successive attempts, but cannot change ownership."""
    def __init__(self, size, session):
        _lineup(size, session)
        self.size = size
        self.session = session
        self._ids = self._last = None
        self._lost = False
        self.play(None)

    def play(self, attempt):
        self._frames = self._times = ()
        self._tick = None
        self._elapsed = 0
        self._started = self._finished = False
        if attempt is not None:
            self._frames, self._times = _validate(attempt, self.size)

    def step(self, manager, config, packet):
        if self._lost:
            return "lost"
        slots = _slots(config, packet, self.size, self.session)
        if slots is None:
            self._lost = self._ids is not None
            return "lost" if self._lost else "waiting"
        ids = tuple(p.player_id for p in config.player_configurations)
        info = packet.match_info
        now = info.seconds_elapsed
        if not isfinite(now) or (self._ids is not None and (ids != self._ids or now < self._last)):
            self._lost = True
            return "lost"
        self._ids, self._last = ids, now
        if self._finished:
            return "finished"
        if self._started and info.match_phase in (flat.MatchPhase.GoalScored, flat.MatchPhase.Replay):
            self._finished = True
            return "finished"
        if (not self._frames or not packet.balls
                or info.match_phase not in (flat.MatchPhase.Kickoff, flat.MatchPhase.Active)):
            # RLBot's seconds_elapsed also ticks while paused.
            self._tick = None
            return "waiting"
        if self._tick == now:
            return "playing"
        if self._tick is not None:
            self._elapsed += now - self._tick
        self._tick = now
        self._started = True
        self._send(manager, slots)
        return "finished" if self._finished else "playing"

    def _send(self, manager, slots):
        duration = self._times[-1]
        # Stretch short drills, scaling velocities to match the playback clock.
        play_time = max(MIN_PLAY_TIME, duration)
        rate = duration / play_time
        elapsed = self._elapsed - LEAD_IN
        t = max(0., min(duration, elapsed * rate))
        speed = rate if 0 <= elapsed and t < duration else 0.
        self._finished = elapsed >= play_time + END_HOLD
        i = min(len(self._times) - 2, bisect_right(self._times, t) - 1)
        a, b = self._frames[i:i + 2]
        fraction = (t - a["t"]) / (b["t"] - a["t"])
        ball = flat.DesiredBallState(_physics(a["ball"], b["ball"], fraction, speed))
        cars = {}
        for index, slot in enumerate(slots):
            left, right = a["cars"][slot], b["cars"][slot]
            boost = left["boost"] + fraction * (right["boost"] - left["boost"])
            cars[index] = flat.DesiredCarState(_physics(left, right, fraction, speed), boost)
        manager.set_game_state_parts(balls={0: ball}, cars=cars)
