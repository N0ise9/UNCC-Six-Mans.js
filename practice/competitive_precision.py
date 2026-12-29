"""Independent, read-only rechecks of the original level-seven Academy motors."""
from secrets import randbits

from academy_suite import ORDER, curriculum


def _slice(root, key, run, generation, cases):
    from academy_mechanics import _simulate
    from academy_recall import Certificate, _load
    folder = root / "mechanics" / key
    if key == "air_bump" and (folder / "course-2").is_dir():
        folder = folder / "course-2"
    path = folder / "level-7.pt"
    cert = Certificate(path, run, generation)
    frozen = _load(key, cert, path.stat().st_mtime_ns)
    return _simulate(frozen, cases, practice=None)


def check(root, pool, key, variant):
    """Run one fresh graduation paper, never the cached answers or teaching routine."""
    from academy_train import EXAM, load, Driver, controller, examine_course
    from academy_mechanics import cases
    from academy_feedback import measures
    from match_skills import _certificate
    from torch.random import fork_rng

    if key not in ORDER or variant not in (0, 1, 2):
        raise ValueError("Unknown graduation test")
    skill = curriculum(key)
    seed = (1 << 251) | randbits(192)
    if key == "driving":
        source = load(root / "ground-7.pt")
        with fork_rng(devices=[]):
            model = Driver(precision=True)
        model.load_state_dict(source["model"])
        result = examine_course(seed, EXAM, 7, (0, 1, 3)[variant], controller(model.eval()))
    else:
        source = _certificate(root, key)
        starts = list(cases(key, seed, EXAM, 7, variant))
        jobs = [(root, key, int(source["run"]), int(source["generation"]), starts[i:i+50])
                for i in range(0, EXAM, 50)]
        trials = []
        for i in range(0, len(jobs), pool.workers):
            parts = pool.wave(_slice, jobs[i:i+pool.workers])
            trials.extend(t for part in parts for t in part)
        result, _ = measures(skill, dict(level=7, practiceRadius=skill.levels[-1].radius), trials)
    result.update(qualified=skill.graduation_passes(result, EXAM), seed=str(seed), variant=variant)
    return result


def next_paper(state):
    results = state.setdefault("precision", {})
    # Repeat all three independent exams per skill. Count a skill only when
    # every paper is finished. Preserve failures instead of re-rolling a pass.
    key = next((k for k in ORDER if len(results.get(k, ())) < 3), None)
    if key is not None:
        return key, len(results.get(key, ()))


def record(report, state, key, variant, paper):
    if (key, variant) != next_paper(state):
        raise ValueError("Out-of-order precision paper")
    tests = state["precision"].setdefault(key, [])
    tests.append(paper)
    status = report["mechanical"]
    status.update(lastSkill=key, lastTest=len(tests), lastPassed=paper["passed"],
                  lastTotal=paper["total"], lastQualified=paper["qualified"])
    if not paper["qualified"] and key not in status["failed"]:
        status["failed"].append(key)
    if len(tests) == 3:
        status["checked"] += 1


def recheck(home, pool, report, state):
    request = next_paper(state)
    if request:
        record(report, state, *request, check(home / "academy", pool, *request))
