"""Build LAN rosters and recognize only our own previously dispatched teams."""
from collections import Counter
import json
import os
import time

from rlbot import config, flat

from lan_lineup import (DEFAULT, HOME, ROOT, SIDES, LineupError, catalog, generation,
                        resolve, selection)
from neural_live import ready
from policy import save_snapshot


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
        self.path = home / "lan-active.json"
        self.last = self.next_try = 0
        self.labels = self.choices = self.warning = None
        self.managed = []
        self.active = None
        self.ids = None
        try:
            data = json.loads(self.path.read_bytes())
            self.managed = data["managed"]
            self.ids = data["ids"]
            self.labels = data.get("active")
        except (OSError, KeyError, ValueError, TypeError):
            pass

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
            choices = self.choices = selection(self.home)
            bots = catalog(self.home) if any(k.startswith("b-") for k in choices) else {}
            models = {}
            for code in choices:
                if code == "norm" and not ready(self.home / "neural", teams, self_play=True):
                    raise LineupError("No compatible Neural Norm model is ready for this match.")
                if gen := generation(code):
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
            return self.choices == selection(self.home)
        except LineupError:
            return False

    def sent(self, cfg, filling):
        self.active = self.ids = None
        self.managed = signature(cfg) if filling else []
        self.warning = None
        self.publish(time.monotonic(), force=True)

    def observe(self, cfg, packet, active, now):
        if not active or not self.owns(cfg):
            if self.active:
                self.active = None
                self.publish(now, force=True)
            return
        expected = sorted([p.team, p.player_id] for p in cfg.player_configurations)
        if (not packet or any(not p.is_bot for p in packet.players)
                or sorted([p.team, p.player_id] for p in packet.players) != expected):
            return
        self.ids = expected
        changed = self.active != self.labels
        self.active = self.labels
        self.publish(now, force=changed)

    def publish(self, now, force=False):
        if force or now >= self.last + 4:
            self.last = now
            try:
                save_snapshot(self.path, dict(time=time.time(), pid=os.getpid(), managed=self.managed,
                              ids=self.ids, active=self.active, warning=self.warning, choices=self.choices))
            except OSError:
                pass  # Display status must never block releasing seats for a player.
