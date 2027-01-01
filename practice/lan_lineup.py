"""Local spectator team choices. Only names and opaque IDs cross the dashboard API."""
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import tomllib

import psutil
from rlbot import config, flat

from match_live import available as match_available, enabled
from policy import HOME, save_snapshot


ROOT = Path(__file__).resolve().parent
PACK = ROOT / ".local" / "botpack-r63"
NORM = "norm/practice"
DEFAULT = ("norm", "norm")
SIDES = ("blue", "orange")
SIZES = (1, 2, 3)
CHOICE = re.compile(r"norm(?:-[1-9][0-9]{0,14})?|b-[0-9a-f]{16}")


class LineupError(ValueError):
    pass


def key(value):
    return "b-" + sha256(value.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Opponent:
    id: str
    name: str
    sizes: tuple
    file: Path | None = None
    skill: flat.PsyonixSkill | None = None

    def seat(self, team, name):
        if not self.file:
            return config.load_psyonix_config(team, self.skill, name_override=name)
        try:
            player = config.load_player_config(self.file, team, name_override=name)
        except config.ConfigParsingException:
            # Some pack releases have an invalid cosmetic preset.
            player = config.load_player_config(self.file, team, name_override=name, loadout_override="")
        return player


def _inside(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or not relative:
        raise ValueError("Expected a local relative path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("File outside bot folder")
    return path


def _read_bot(file, root):
    # The drop folder accepts trusted native Windows packs. Never let a
    # dashboard request supply a filename, executable, shell or arguments.
    if not file.resolve().is_relative_to(root.resolve()) or file.stat().st_size > 65536:
        return
    raw = file.read_bytes()
    data = tomllib.loads(raw.decode("utf-8"))
    s = data["settings"]
    folder = file.parent.resolve()
    base = _inside(folder, s.get("root_dir") or ".")
    exe = _inside(base, s["run_command"])
    if (exe.suffix.lower() != ".exe" or not exe.is_file()
            or not re.fullmatch(r"[a-zA-Z0-9_./\\-]+", s["run_command"])):
        return
    if s.get("loadout_file"):
        _inside(folder, s["loadout_file"])
    name, agent = s["name"].strip(), s["agent_id"].strip()
    if (not name or len(name) > 64 or not name.isprintable() or not agent or not agent.isprintable()
            or agent.casefold().startswith("norm/") or name.casefold().split()[0] == "norm"):
        return
    tags = {tag.lower() for tag in data.get("details", {}).get("tags", [])}
    sizes = {i for i in SIZES if f"{i}v{i}" in tags}
    # These pack agents have size tags but train for a different arena or need
    # game-state setting. A multi-mode agent such as Nexto also supports Soccar.
    if agent.casefold() in ("nuclear/droppy/0.1", "rocketforge/swishy/v1.04"):
        return
    if tags.intersection(("teamplay", "teamwork")):
        sizes.update((2, 3))
    elif tags.intersection(("heatseeker", "dropshot", "hoops", "snowday")):
        return
    if name.casefold().endswith(" 3v3"):
        sizes = {3}
    identity = str(file.relative_to(root)).casefold() + sha256(raw).hexdigest()
    bot = Opponent(key(root.name + identity), name, tuple(sorted(sizes)) or SIZES, file)
    for team in (0, 1):
        seat = bot.seat(team, name)
        if seat.variety.agent_id != agent or seat.variety.run_command != s["run_command"]:
            return
        seat.pack()
    return bot


def catalog(home=HOME, pack=PACK):
    result = {}
    for skill, name in ((flat.PsyonixSkill.AllStar, "All-Star"), (flat.PsyonixSkill.Pro, "Pro"),
                        (flat.PsyonixSkill.Rookie, "Rookie"), (flat.PsyonixSkill.Beginner, "Beginner")):
        code = key("psy/" + name)
        result[code] = Opponent(code, name + " (built-in)", SIZES, skill=skill)
    seen = set()
    for root in (pack, home / "LAN Bots"):
        for file in sorted(root.glob("*/*bot.toml")):
            if file.name != "bot.toml" and not file.name.endswith(".bot.toml"):
                continue
            try:
                bot = _read_bot(file, root)
                if bot and bot.name.casefold() not in seen:
                    result[bot.id] = bot
                    seen.add(bot.name.casefold())
            except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError,
                    RuntimeError, config.ConfigParsingException):
                continue
    return result


def _choices(choices, *, match=False):
    if len(choices) != 2 or any(not isinstance(k, str) or not CHOICE.fullmatch(k) for k in choices):
        raise LineupError("Select a bot for each side.")
    if match and any(generation(code) for code in choices):
        raise LineupError("Choose the latest Phase 2 Norm or a local bot.")
    return tuple(choices)


def selection(home):
    match = enabled(home)
    folder = home / "match" if match else home
    try:
        data = json.loads((folder / "lan-teams.json").read_bytes())
        return _choices([data[k] for k in SIDES], match=match)
    except FileNotFoundError:
        return DEFAULT
    except (OSError, ValueError, KeyError, TypeError):
        raise LineupError("Saved team settings are unreadable. Save your lineup again.") from None


def generation(choice):
    return int(choice[5:]) if choice.startswith("norm-") else None


def resolve(choices, bots, models, *, teams=(0, 1), humans=()):
    allowed = set(SIZES)
    labels = []
    for side, value in enumerate(_choices(choices)):
        if side not in teams:
            labels.append("Players" if side in humans else "Open")
        elif value in bots:
            labels.append(bots[value].name)
            allowed.intersection_update(bots[value].sizes)
        elif value == "norm":
            labels.append("Norm · Latest")
        elif (gen := generation(value)) and gen in models:
            labels.append(f"Norm · Gen {gen:,}")
            allowed.intersection_update(models[gen])
        else:
            raise LineupError("A selected bot or generation is unavailable. Refresh and choose again.")
    if not allowed:
        raise LineupError("These two choices have no compatible team size.")
    return labels, sorted(allowed)


def _archive(numbers):
    python = sys.executable if numbers else ROOT / ".local" / "neural311" / "Scripts" / "python.exe"
    command = [str(python), "-B", "lan_models.py"]
    args = ["pin", *map(str, numbers)] if numbers else ["list"]
    try:
        result = subprocess.run(command + args, cwd=ROOT, capture_output=True, timeout=45,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise LineupError("Could not load that generation. Refresh the saved models and try again.") from None


def playing_generation(folder, now, since=0, controls=None):
    """Only accept a fresh report from a running driver for this dispatch."""
    try:
        data = json.loads((folder / "playing.json").read_bytes())
        pid, gen = data["pid"], data["generation"]
        stamp = datetime.fromisoformat(data["updatedAt"])
        age = (now - stamp).total_seconds()
        if (type(data["version"]) is int and data["version"] == 1 and type(pid) is int and pid > 0
                and type(gen) is int and gen >= 0 and 0 <= age < 10 and stamp.timestamp() >= since
                and psutil.pid_exists(pid)):
            if controls is not None:
                from match_controls import LEAGUE_MODES, MODES
                mode, n, base = data.get("controlMode"), data.get("controlUpdates"), data.get("foundationGeneration")
                if mode in MODES and type(n) is int and type(base) is int and 0 <= base <= gen and 0 <= n <= gen-base:
                    controls.update(controlMode=mode, controlUpdates=n, foundationGeneration=base)
                    if mode in ("learner", *LEAGUE_MODES) and data.get("autonomous") is True:
                        controls["autonomous"] = True
            return gen
    except (OSError, ValueError, KeyError, TypeError, OverflowError, psutil.Error):
        pass
    return None


def _active(home, status, match):
    active = status.get("active")
    if not active:
        return None
    if match:
        controls = {}
        gen = playing_generation(home / "match", datetime.now(timezone.utc), status.get("sent", 0), controls)
        for side in SIDES:
            if active[side] == "Norm · Latest" and gen is not None:
                name = {"champion": "Champion", "league": "League learner"}.get(controls.get("controlMode"))
                active[side] = f"Norm · {name} {controls['controlUpdates']:,}" if name else f"Norm · Gen {gen:,}"
        return active
    try:
        live = json.loads((home / "neural" / "live.json").read_bytes())
        if 0 <= time.time() - live["updated"] / 1000 < 5:
            common = (live.get("exhibition") or {}).get("generation") or live.get("generation")
            assigned = live.get("assigned", [common, common])
            for side, gen in zip(SIDES, assigned, strict=True):
                if active[side] == "Norm · Latest" and type(gen) is int and gen > 0:
                    active[side] = f"Norm · Gen {gen:,}"
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return active


def dashboard(request=None, *, home=HOME, pack=PACK, archive=_archive, host=False, control_mode=None):
    match = enabled(home)
    folder = home / "match" if match else home
    (home / "LAN Bots").mkdir(parents=True, exist_ok=True)
    bots = catalog(home, pack)
    result = dict(host=host, bots=[dict(id=b.id, name=b.name, sizes=b.sizes)
                                   for b in sorted(bots.values(), key=lambda b: b.name.casefold())],
                  active=None, generations=[])
    try:
        current = selection(home)
    except LineupError as error:
        current = DEFAULT
        if request is None:
            result["warning"] = str(error)
    if request is not None:
        request = _choices(request, match=match)
    if match:
        from match_controls import MODES, selection as selected_controls
        from league_live import available as league_available
        if control_mode is not None and control_mode not in MODES:
            raise LineupError("Choose a valid Norm controller.")
        for mode, key, label in (("champion", "championUpdate", "champion"), ("league", "leagueUpdate", "learner")):
            snapshot = league_available(home, learner=mode == "league")
            if snapshot is not None:
                result[key] = snapshot[1]
            elif control_mode == mode:
                raise LineupError(f"The latest league {label} is unavailable. Refresh the lineup.")
        result["controlMode"] = control_mode or selected_controls(folder)
        result["normAvailable"] = match_available(home) is not None
    elif control_mode is not None:
        raise LineupError("Independent controls require Phase 2.")
    else:
        try:
            pins = sorted({generation(code) for code in request or () if generation(code)})
            if pins:
                archive(pins)
            result["generations"] = archive([])
        except LineupError as error:
            if pins:
                raise
            result["warning"] = str(error)
    available = {row["generation"]: row["sizes"] for row in result["generations"]}
    if request is not None:
        resolve(request, bots, available)
        settings = dict(zip(SIDES, request))
        if match and (control_mode is not None or result["controlMode"] != "learner"):
            settings["controlMode"] = result["controlMode"]
        save_snapshot(folder / "lan-teams.json", settings)
        if match:
            result["normAvailable"] = match_available(home) is not None
        current = request
    else:
        try:
            resolve(current, bots, available)
        except LineupError as error:
            result["warning"] = str(error)
    result.update(zip(SIDES, current))
    try:
        status = json.loads((folder / "lan-active.json").read_bytes())
        if (host and 0 <= time.time() - status["time"] <= 12
                and (not match or psutil.pid_exists(status["pid"]))):
            result["active"] = _active(home, status, match)
            if status.get("warning") and list(current) == status.get("choices"):
                result["warning"] = status["warning"]
    except (OSError, ValueError, TypeError, KeyError, OverflowError, psutil.Error):
        pass
    return result


if __name__ == "__main__":
    from start import host_running
    try:
        if sys.argv[1:] == ["list"]:
            reply = dashboard(host=host_running())
        elif len(sys.argv) in (4, 5) and sys.argv[1] == "save":
            reply = dashboard(sys.argv[2:4], host=host_running(), control_mode=sys.argv[4] if len(sys.argv) == 5 else None)
        else:
            raise LineupError("Invalid lineup request.")
    except LineupError as exc:
        reply = dict(error=str(exc))
    print(json.dumps(reply, allow_nan=False))
