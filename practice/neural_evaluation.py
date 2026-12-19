"""Background CPU-only evaluation. This process never connects to a game."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from random import Random
import sys
from time import monotonic, sleep

import psutil
import torch

from neural_data import held_scenes
from neural_model import Agent, NeuralTeam, load_tensors, save_tensors
from neural_play import ScriptedTeam, frozen_teacher
from neural_trials import MIN_SEEDS, MIN_SKILL_TRIALS, SKILLS, play_match, promotion_gate, run_skill
from policy import HOME, save_snapshot
from scenes import valid_scene


MODES = (1, 2, 3)
RIVALS = ("aggressive", "defensive")
# The order is part of the resumable file format. Four games form one
# comparison: the incumbent on each side, then the candidate on each side.
SHARED = [(size, style, i, candidate, side)
          for i in range(MIN_SEEDS) for style in RIVALS for size in MODES
          for candidate in (False, True) for side in (0, 1)]
LEGACY_GAMES = SHARED[:192]
# When both policies beat the scripted opponents, direct games can still
# distinguish them. Keep the same seed groups and swap colors here too.
GAMES = SHARED + [(size, "direct", i, True, side)
                  for i in range(MIN_SEEDS) for size in MODES for side in (0, 1)]
DRILLS = [(size, skill, i, candidate)
          for skill in SKILLS for i in range(MIN_SKILL_TRIALS)
          for size in MODES for candidate in (False, True)]


def _seed(generation, size, phase, index):
    # A distinct domain from the trainer's 63-bit seeds. Both sides and
    # both versions get the same start, with fresh starts each generation.
    key = f"held-out-v1/{generation}/{size}/{phase}/{index}"
    return (1 << 80) | int.from_bytes(sha256(key.encode()).digest()[:8], "big")


def _digest(path):
    try:
        return sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _read(path):
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Invalid evaluation file")
    return value


def mode_champions(root):
    """One atomic index points to immutable, independently approved models."""
    path = root / "mode-champions.json"
    index = _read(path) if path.exists() else {}
    result = {}
    for size, item in index.items():
        gen = item.get("generation") if isinstance(item, dict) else None
        if (size not in ("1", "2", "3") or type(gen) is not int or not 0 < gen < 2**53
                or not item.get("receipt") or item["receipt"] != _digest(root / "champions" / f"{gen}.json")):
            raise ValueError("Invalid mode champion index")
        result[size] = gen
    return result


def approved_checkpoint(root, size, gen):
    archive = root / "champions" / f"{gen}.pt"
    receipt = _read(archive.with_suffix(".json"))
    checks = receipt.get("checks")
    if (size not in MODES or mode_champions(root).get(str(size)) != gen or receipt.get("generation") != gen
            or receipt.get("completed") != len(GAMES) or receipt.get("total") != len(GAMES)
            or receipt.get("skillTrials") != len(DRILLS) or receipt.get("skillTotal") != len(DRILLS)
            or not isinstance(checks, list) or len(checks) != len(MODES)
            or any(not isinstance(c, dict) or c.get("size") != n or type(c.get("accepted")) is not bool
                   for n, c in zip(MODES, checks))
            or not checks[size - 1]["accepted"]
            or receipt.get("approvedModes") != [c["size"] for c in checks if c["accepted"]]
            or receipt.get("passed") is not all(c["accepted"] for c in checks)
            or receipt.get("championSha256") != _digest(archive)):
        raise ValueError("Missing or mismatched mode approval")
    record, policy = _checkpoint(archive)
    if record["generation"] != gen:
        raise ValueError("Mismatched mode generation")
    return record, policy


def _schedule(state):
    # Finish a paused v1 assessment under its original rules and opponents.
    return LEGACY_GAMES if state["version"] == 1 else GAMES


def _checkpoint(path):
    record = load_tensors(path)
    if (type(record["version"]) is not int or type(record["generation"]) is not int
            or not 0 < record["generation"] < 2**53):
        raise ValueError("Invalid assessment generation")
    agent = Agent()
    if (any(value.dtype != torch.float32 for value in record["agent"].values())
            or not torch.equal(agent.prior, record["agent"]["prior"])):
        raise ValueError("Invalid neural controller format")
    agent.load_state_dict(record["agent"], strict=True)
    return {"version": record["version"], "agent": agent.state_dict(), "generation": record["generation"]}, NeuralTeam(agent.eval())


def _starts(home, generation):
    held = held_scenes(home / "neural-replays.json")
    selected = {}
    for size in MODES:
        rows = [row for row in held[size] if valid_scene(row, size)]
        rng = Random(_seed(generation, size, "starts", 0))
        selected[str(size)] = rng.sample(rows, min(len(rows), MIN_SEEDS // 2))
    return selected


def _begin(home, root):
    progress = root / "assessment-progress.json"
    context = root / "testing-context.json"
    testing = root / "testing.pt"
    champion = root / "champion.pt"
    if progress.exists():
        state = _read(progress)
        if (state.get("version") not in (1, 2, 3) or state["testing"] != _digest(testing)
                or state["context"] != _digest(context)):
            raise ValueError("Evaluation inputs changed while paused")
        candidate, policy = _checkpoint(testing)
        if candidate["generation"] != state["generation"]:
            raise ValueError("Inconsistent test generation")
    else:
        path = root / "candidate.pt"
        if not path.exists():
            return None
        candidate, policy = _checkpoint(path)
        generation = candidate["generation"]
        report = root / "assessment.json"
        if report.exists():
            prior = _read(report)
            if prior["completed"] != prior["total"] or prior.get("skillTrials") != prior.get("skillTotal"):
                raise ValueError("Missing unfinished assessment state")
            if generation <= prior["generation"]:
                return None
        if champion.exists() and generation <= load_tensors(champion)["generation"]:
            return None
        incumbents = mode_champions(root)
        if generation <= max(incumbents.values(), default=0):
            return None
        save_tensors(testing, candidate)
        save_snapshot(context, {"teacher": frozen_teacher(), "starts": _starts(home, generation)})
        state = {"version": 3, "generation": generation, "testing": _digest(testing), "incumbents": incumbents,
                 "context": _digest(context), "incumbent": _digest(champion), "games": [], "skills": []}
        save_snapshot(progress, state)
    frozen = _read(context)
    return state, frozen, candidate, policy


def _validate(state):
    games, skills = state["games"], state["skills"]
    if (type(state["version"]) is not int or state["version"] not in (1, 2, 3)
            or type(state["generation"]) is not int or state["generation"] < 1
            or not isinstance(games, list) or len(games) > len(_schedule(state))
            or any(not isinstance(score, list) or len(score) != 2
                   or any(type(n) is not int or not 0 <= n <= 18000 for n in score) for score in games)
            or not isinstance(skills, list) or len(skills) > len(DRILLS)
            or any(type(hit) is not bool for hit in skills)
            or (skills and len(games) != len(_schedule(state)))):
        raise ValueError("Invalid evaluation progress")


def _report(root, state, gates=None):
    rows = {size: dict(size=size, wins=0, losses=0, draws=0, goalsFor=0, goalsAgainst=0) for size in MODES}
    baseline = {size: row.copy() for size, row in rows.items()}
    direct = {size: row.copy() for size, row in rows.items()}
    schedule = _schedule(state)
    for (size, style, _, candidate, _), (own, other) in zip(schedule, state["games"]):
        row = (direct if style == "direct" else rows if candidate else baseline)[size]
        row["wins" if own > other else "losses" if own < other else "draws"] += 1
        row["goalsFor"] += own
        row["goalsAgainst"] += other
    total = len(schedule)
    done = len(state["games"])
    report = {
        "generation": state["generation"], "completed": done, "total": total,
        "modes": list(rows.values()), "baseline": list(baseline.values()),
        "passed": bool(gates and all(g["accepted"] for g in gates)),
        "skillTrials": len(DRILLS) if gates else min(len(DRILLS) - 1, len(state["skills"])),
        "skillTotal": len(DRILLS), "checks": gates or [],
    }
    legacy = state["version"] == 1
    if not legacy:
        report["direct"] = list(direct.values())
        report["incumbents"] = state["incumbents"]
    if not legacy and gates:
        report["approvedModes"] = [g["size"] for g in gates if g["accepted"]]
    if report["passed"] or report.get("approvedModes"):
        archive = root / "champions" / f'{state["generation"]}.pt'
        report["championSha256"] = _digest(root / "champion.pt" if legacy else archive)
        if not report["championSha256"]:
            raise ValueError("Missing approved controller")
        receipt = root / "champions" / f'{state["generation"]}.json'
        if receipt.exists():
            if _read(receipt) != report:
                raise ValueError("Conflicting champion receipt")
        else:
            save_snapshot(receipt, report)
        if not legacy:
            updated = state["incumbents"] | {str(size): state["generation"] for size in report["approvedModes"]}
            save_snapshot(root / "mode-champions.json", {
                size: {"generation": gen, "receipt": _digest(root / "champions" / f"{gen}.json")}
                for size, gen in updated.items()})
    if gates:
        save_snapshot(root / "last-result.json", report)
    save_snapshot(root / "assessment.json", report)


def _gates(state):
    schedule = _schedule(state)
    if len(state["games"]) != len(schedule) or len(state["skills"]) != len(DRILLS):
        raise ValueError("Incomplete assessment")
    matches = {size: {style: [] for style in RIVALS} for size in MODES}
    skills = {size: {skill: [] for skill in SKILLS} for size in MODES}
    for i in range(0, min(len(schedule), len(SHARED)), 4):
        size, style = schedule[i][:2]
        delta = [own - other for own, other in state["games"][i:i + 4]]
        matches[size][style].append((delta[:2], delta[2:]))
    for i in range(len(SHARED), len(schedule), 2):
        size = schedule[i][0]
        delta = [own - other for own, other in state["games"][i:i + 2]]
        matches[size].setdefault("direct", []).append(([-d for d in reversed(delta)], delta))
    for i in range(0, len(DRILLS), 2):
        size, skill = DRILLS[i][:2]
        skills[size][skill].append(state["skills"][i:i + 2])
    return [dict(size=size, **promotion_gate(matches[size], skills[size], legacy=state["version"] == 1))
            for size in MODES]


def _same(path, expected):
    record = load_tensors(path)
    return (record["generation"] == expected["generation"]
            and record["agent"].keys() == expected["agent"].keys()
            and all(torch.equal(value, expected["agent"][name]) for name, value in record["agent"].items()))


def _finish(root, state, candidate, stop):
    gates = _gates(state)
    champion = root / "champion.pt"
    legacy = state["version"] == 1
    approved = {str(g["size"]): state["generation"] for g in gates if g["accepted"]}
    passed = len(approved) == len(MODES) if legacy else bool(approved)
    changed = _digest(champion) != state["incumbent"]
    # A stop after champion publication but before the final receipt may
    # resume here. No other replacement is allowed during assessment.
    if changed and not (legacy and passed and champion.exists() and _same(champion, candidate)):
        raise ValueError("Incumbent changed during assessment")
    if not legacy:
        previous = state["incumbents"]
        if mode_champions(root) not in (previous, previous | approved):
            raise ValueError("Mode champion changed during assessment")
        if candidate["generation"] != state["generation"] or state["generation"] <= max(previous.values(), default=0):
            raise ValueError("Stale assessment")
    if stop():
        raise InterruptedError
    if passed:
        archive = root / "champions" / f'{state["generation"]}.pt'
        if legacy and not changed and archive.with_suffix(".json").exists():
            raise ValueError("Assessment generation already approved")
        if archive.exists():
            if not _same(archive, candidate):
                raise ValueError("Champion archive already contains different weights")
        else:
            save_tensors(archive, candidate)
        if legacy and not changed:
            save_tensors(champion, candidate)
    _report(root, state, gates)
    for name in ("assessment-progress.json", "testing.pt", "testing-context.json"):
        (root / name).unlink(missing_ok=True)


def assess(home, stop=lambda: False):
    """Finish one frozen candidate, even when training publishes a newer one."""
    if stop():
        raise InterruptedError
    root = home / "neural"
    frozen = _begin(home, root)
    if frozen is None:
        return False
    state, context, candidate, challenger = frozen
    _validate(state)
    games, skills = state["games"], state["skills"]
    if len(skills) == len(DRILLS):
        _finish(root, state, candidate, stop)
        return True
    champion = root / "champion.pt"
    if _digest(champion) != state["incumbent"]:
        raise ValueError("Incumbent changed during assessment")
    weights = context["teacher"]
    incumbents = state.get("incumbents", {})
    if mode_champions(root) != incumbents:
        raise ValueError("Mode champion changed during assessment")
    default = (_checkpoint(champion)[1] if state["incumbent"]
               else ScriptedTeam("current", weights=weights))
    teams = {size: (approved_checkpoint(root, size, incumbents[str(size)])[1]
                    if str(size) in incumbents else default, challenger) for size in MODES}
    opponents = {style: ScriptedTeam(style, weights=weights) for style in RIVALS}
    generation = state["generation"]
    next_poll = 0.

    def cancelled():
        nonlocal next_poll
        now = monotonic()
        if now >= next_poll:
            next_poll = now + .2
            return stop()
        return False

    def publish():
        save_snapshot(root / "assessment-progress.json", state)
        _report(root, state)

    _report(root, state)
    try:
        for size, style, index, new, side in _schedule(state)[len(games):]:
            if stop():
                raise InterruptedError
            seed = _seed(generation, size, "match", index)
            starts = context["starts"][str(size)]
            scene = starts[index // 2] if index % 2 and index // 2 < len(starts) else None
            rival = teams[size][0] if style == "direct" else opponents[style]
            players = (rival, teams[size][new]) if side else (teams[size][new], rival)
            scores = play_match(size, seed, *players, scene=scene, stop=cancelled)
            games.append([scores[side], scores[1 - side]])
            publish()
        for size, skill, index, new in DRILLS[len(skills):]:
            if stop():
                raise InterruptedError
            seed = _seed(generation, size, skill, index)
            rng = Random(_seed(generation, size, skill + "-opposition", index))
            hit = run_skill(size, seed, index % (2 * size), skill, teams[size][new],
                             opponents[rng.choice(RIVALS)], difficulty=rng.uniform(.1, 1.), stop=cancelled,
                             legacy=state["version"] < 3)
            skills.append(hit)
            if len(skills) % 8 == 0:
                publish()
    except InterruptedError:
        publish()
        raise
    _validate(state)
    _finish(root, state, candidate, stop)
    return True


@contextmanager
def _owner(root):
    """A restarting trainer must not race a previous evaluator's final save."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "assessment.lock").open("a+b") as lock:
        if sys.platform == "win32":
            import msvcrt
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except PermissionError as error:
                raise BlockingIOError("Another process owns the assessment lock") from error
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--parent", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if psutil.WINDOWS else 10)

    def stop():
        return ((args.parent is not None and not psutil.pid_exists(args.parent))
                or (HOME / "training.paused").exists() or (HOME / "replays.stop").exists())

    try:
        with _owner(HOME / "neural"):
            diagnose = args.watch
            while not stop():
                if diagnose:
                    # Independent of approval. A failed or interrupted panel
                    # never changes the frozen match schedule or its results.
                    try:
                        from neural_quality import measure_panel
                        measure_panel(HOME / "neural", stop)
                    except InterruptedError:
                        return
                    except Exception as error:
                        print(f"Follow-up diagnostics deferred ({type(error).__name__}).", flush=True)
                    try:
                        from neural_quality import measure_transfer
                        measure_transfer(HOME / "neural", stop)
                    except InterruptedError:
                        return
                    except Exception as error:
                        print(f"Skill comparison deferred ({type(error).__name__}).", flush=True)
                    diagnose = False
                try:
                    assessed = assess(HOME, stop)
                    diagnose = assessed
                except InterruptedError:
                    return
                except Exception as error:
                    if not args.watch:
                        raise
                    print(f"Assessment pending ({type(error).__name__}). No approval issued.")
                    assessed = False
                if not args.watch:
                    return
                if not assessed:
                    for _ in range(10):
                        if stop():
                            return
                        sleep(.5)
    except BlockingIOError:
        print("Another assessment process is still running.")


if __name__ == "__main__":
    main()
