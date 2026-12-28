"""Build LAN rosters and recognize only our own previously dispatched teams."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
import time

from rlbot import config, flat

from lan_lineup import (DEFAULT, HOME, ROOT, SIDES, LineupError, catalog, generation,
                        playing_generation, resolve, selection)
from match_live import available, enabled
from neural_live import ready as legacy_ready
from policy import save_snapshot


def ready(home, teams, self_play=False):
    """Validate the entire resulting roster, including humans already playing."""
    if not enabled(home):
        return legacy_ready(home / "neural", teams, self_play)
    return (set(teams) == {0, 1} and all(teams.count(side) <= 3 for side in (0, 1))
            and available(home) is not None)


def seats(teams, choices=DEFAULT, bots=None):
    """One launch for the Norm fleet. RLBot handles other agents' hivemind settings."""
    players = []
    norms = []
    names = Counter()
    for team in teams:
        choice = choices[team]
        if choice.startswith("norm"):
            number = len(norms) + 1
            name = "Norm" if number == 1 else f"Norm {number}"
            if gen := generation(choice):
                name += f" G{gen}"
            player = config.load_player_config(ROOT / "bot.toml", team, name_override=name,
                                               auto_start=not norms)
            norms.append(player)
        else:
            bot = bots[choice]
            names[choice] += 1
            name = bot.name if names[choice] == 1 else f"{bot.name} {names[choice]}"
            player = bot.seat(team, name)
            if getattr(player.variety, "hivemind", False):
                # RLBot groups processes by the original name and team before
                # suffixing individual cars in its published configuration.
                player.variety.name = bot.name
        players.append(player)
    if norms:
        leader = norms[0].variety
        leader.environment = [*leader.environment,
                              flat.EnvironmentVariable(name="NORM_CARS", value=str(len(norms))),
                              flat.EnvironmentVariable(name="NORM_LAN_LATEST", value="1")]
    return players


def signature(cfg):
    result = []
    seen = Counter()
    for p in cfg.player_configurations:
        bot = p.variety
        if isinstance(bot, flat.CustomBot):
            code = bot.agent_id
        elif isinstance(bot, flat.PsyonixBot):
            code = f"stock:{int(bot.bot_skill)}"
        else:
            return []
        seen[bot.name] += 1
        name = bot.name if seen[bot.name] == 1 else f"{bot.name} ({seen[bot.name]})"
        result.append([p.team, code, name])
    return sorted(result)


class Teams:
    def __init__(self, home=HOME):
        self.home = home
        self.match = enabled(home)
        self.last_phase, self.refresh = None, 0
        self.path = (home / "match" if self.match else home) / "lan-active.json"
        self.sent_at = 0
        self.last = self.next_try = 0
        self.labels = self.choices = self.warning = None
        self.managed = []
        self.active = None
        self.ids = None
        try:
            data = json.loads(self.path.read_bytes())
            if not isinstance(data, dict) or (self.match and not data.get("ids")):
                # A previous watcher must have confirmed the exact player IDs.
                return
            self.managed = data["managed"]
            self.ids = data["ids"]
            self.labels = data.get("labels") or data.get("active")
            self.choices = tuple(data["choices"]) if data.get("choices") else None
            self.sent_at = data.get("sent", 0)
        except (OSError, KeyError, ValueError, TypeError):
            pass

    def heartbeat(self, phase):
        if not self.match:
            return
        tick = time.monotonic()
        if phase == self.last_phase and tick < self.refresh:
            return
        self.last_phase, self.refresh = phase, tick + 3
        folder = self.home / "match"
        now = datetime.now(timezone.utc)
        generation = None
        controls = {}
        if phase == "playing":
            if self.managed and self.choices and "norm" not in self.choices:
                # A pack-only roster has no local Norm driver. Require the
                # matching live cars, and ignore any previous driver's report.
                if self.active:
                    generation = 0
            else:
                generation = playing_generation(folder, now, self.sent_at, controls)
        if generation is None:
            if phase == "playing":
                phase = "connected"
            generation = available(self.home)
        try:
            save_snapshot(folder / "play-status.json", dict(version=1, pid=os.getpid(),
                          updatedAt=now.isoformat(), phase=phase, generation=generation or 0, **controls))
        except OSError:
            pass  # A dashboard write must never prevent a roster change.

    def owns(self, cfg):
        if not cfg or not self.managed or signature(cfg) != self.managed:
            return False
        return self.ids is None or self.ids == sorted([p.team, p.player_id] for p in cfg.player_configurations)

    def prepare(self, teams, now):
        if now < self.next_try:
            return
        self.next_try = now + 2
        size = len(teams) // 2
        try:
            if self.match != enabled(self.home):
                return
            if size not in (1, 2, 3) or any(teams.count(t) != size for t in (0, 1)) or len(teams) != 2*size:
                raise LineupError("Spectator teams must have one, two or three cars on each side.")
            choices = self.choices = selection(self.home)
            bots = catalog(self.home) if any(k.startswith("b-") for k in choices) else {}
            models = {}
            for code in dict.fromkeys(choices):
                if code == "norm" and not ready(self.home, teams, self_play=True):
                    raise LineupError("No compatible Neural Norm model is ready for this match.")
                if gen := generation(code):
                    if self.match:
                        raise LineupError("Choose the latest Phase 2 Norm or a local bot.")
                    import lan_models
                    if not lan_models.ready(self.home / "neural", gen, size):
                        raise LineupError(f"Gen {gen:,} is unavailable for {size}v{size}.")
                    models[gen] = [size]
            labels, allowed = resolve(choices, bots, models)
            if size not in allowed:
                raise LineupError(f"Choose bots that support {size}v{size}. The slots are still open.")
            players = seats(teams, choices, bots)
            self.labels = dict(zip(SIDES, labels), size=size)
            self.warning = None
            return players
        except (ValueError, KeyError, OSError, config.ConfigParsingException) as error:
            note = str(error) if isinstance(error, LineupError) else "Could not load the saved teams."
            if note != self.warning:
                print(note, flush=True)
            self.warning = note
            self.publish(now)

    def unchanged(self):
        try:
            return (self.match == enabled(self.home) and self.choices == selection(self.home)
                    and (not self.match or "norm" not in self.choices or available(self.home) is not None))
        except LineupError:
            return False

    def sent(self, cfg, filling):
        self.active = self.ids = None
        self.managed = signature(cfg) if filling else []
        self.sent_at = time.time()
        self.refresh = 0
        self.warning = None
        self.publish(time.monotonic(), force=True)

    def observe(self, cfg, packet, active, now):
        expected = sorted([p.team, p.player_id] for p in cfg.player_configurations) if active and self.owns(cfg) else []
        if (not expected or not packet or any(not p.is_bot for p in packet.players)
                or sorted([p.team, p.player_id] for p in packet.players) != expected):
            if self.active:
                self.active = None
                self.refresh = 0
                self.publish(now, force=True)
            return
        self.ids = expected
        changed = self.active != self.labels
        self.active = self.labels
        if changed:
            self.refresh = 0
        self.publish(now, force=changed)

    def publish(self, now, force=False):
        if force or now >= self.last + 4:
            self.last = now
            try:
                save_snapshot(self.path, dict(time=time.time(), pid=os.getpid(), managed=self.managed,
                              ids=self.ids, active=self.active, warning=self.warning, choices=self.choices,
                              labels=self.labels, sent=self.sent_at))
            except OSError:
                pass  # Display status must never block releasing seats for a player.
