"""Local replay pretraining with whole-match validation and resumable mixed practice."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np
import torch

from league_imitation import Imitation, combine, known_controls, lesson, mask_history, scores, SOURCE_WEIGHT
from league_play_targets import COUNTERS
from league_replay_decode import DecoderPool
from league_replay_source import stream

READER = (Path(__file__).resolve().parents[1] / "release/neural-reader/"
          "x86_64-pc-windows-msvc/release/examples/league_replay.exe")
REPLAY_FILE = "replay-training.pt"
ENABLED = "replay.enabled"
WINDOW = 32
MAX_ROWS = 110_000
CHECKS = ("heldOut", "baseline", "noHistory", "noHistoryBaseline", "knownControls", "knownControlsBaseline")


def prepare_reader():
    project = Path(__file__).resolve().parents[1]
    rust = project / "companion/replay-reader"
    if READER.is_file() and all(READER.stat().st_mtime >= p.stat().st_mtime for p in
                               (rust/"examples/league_replay.rs", rust/"Cargo.lock", rust/"Cargo.toml")):
        return
    subprocess.run(["node", "--input-type=module", "-e",
                    "import {buildLeagueReader} from './scripts/build-replay-reader.mjs';"
                    "buildLeagueReader(process.cwd())"], cwd=project, timeout=600, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def held_out(key):
    return int(key[:8], 16) % 10 == 0


def decoded(home, cursor, seen, workers):
    """Bound the queue. Prefetched results never advance the saved cursor."""
    pending = deque()
    with (closing(stream(home, cursor)) as rows, DecoderPool(READER, workers) as readers,
          ThreadPoolExecutor(workers) as pool):
        try:
            for after, key, source, raw in rows:
                task = pool.submit(readers.decode, raw) if key not in seen else None
                pending.append((after, key, source, task))
                if len(pending) >= 2*workers:
                    a, k, s, job = pending.popleft()
                    yield a, k, s, job.result() if job else None
            while pending:
                a, k, s, job = pending.popleft()
                yield a, k, s, job.result() if job else None
        finally:
            for *_, job in pending:
                if job:
                    job.cancel()


def lessons(frames, source, device):
    """Bound VRAM for long overtime games. Overlap context, never scored rows."""
    stride = MAX_ROWS//(2*int(frames[0, 1]))
    for i in range(0, len(frames), stride):
        first, stop = max(i-960, 0), min(i+stride, len(frames))
        part = lesson(frames[first:stop+150], source, device)
        c = int(frames[0, 1])*2
        yield type(part)(*(v[(i-first)*c:(stop-first)*c] for v in part))
        del part


def next_share(study, history):
    """Require both imitation transfer and independent, mirrored field tests."""
    pct = study["replayPct"]
    recent = [r for r in history if r["candidateUpdate"] > study["stageSince"]][-3:]
    if (pct == 10 or len(recent) < 3 or study["validation"]-study.get("controlValidationSince", 0) < WINDOW
            or not all(study.get(k) for k in CHECKS)):
        return pct
    if (study["heldOut"]["score"] < study["baseline"]["score"]+3 or
            study["knownControls"]["score"] < study["knownControlsBaseline"]["score"]+3 or
            study["noHistory"]["score"] < study["noHistoryBaseline"]["score"]+3):
        return pct
    rows = [r["headToHead"] for r in recent]
    rate = sum(g["wins"]+.5*g["draws"] for g in rows)/sum(g["games"] for g in rows)
    if pct == 100 and study["trained"] >= 1000 and rate >= .40:
        return 75
    if pct == 75 and study["trained"] >= 5000 and rate >= .50:
        return 40
    if pct == 40 and study["trained"] >= 20000 and rate >= .50 and any(
            r["candidateUpdate"] > study["since"] and r["promote"] for r in history):
        return 10
    return pct


def new_study(step):
    return dict(since=step, stageSince=step, epoch=1, index=0, total=0, trained=0,
                validation=0, skipped=0, duplicates=0, frames=0, examples=0, passes=0,
                batches=0, replayPct=100, bySource=dict.fromkeys(SOURCE_WEIGHT, 0),
                byMode=dict.fromkeys(("1", "2", "3"), 0), **dict.fromkeys(CHECKS))


class ReplaySchool:
    def __init__(self, training, saved=None):
        if not READER.is_file():
            raise FileNotFoundError("Build the league_replay reader before starting replay study")
        self.home = training.home
        self.workers = min(3, training.workers)
        r = training.report
        if bool(saved) != ("replayStudy" in r):
            raise ValueError("Replay cursor and learner must come from the same save")
        if not saved:
            r["replayStudy"] = new_study(r["updates"])
            r["replayWaves"] = 0
            if training.test is None:
                r["nextExam"] = r["updates"]+64
            # Discard the old PPO momentum without invalidating the optimizer
            # layout. Its first fresh rollout will use the post-imitation policy.
            for state in training.model.optimizer.state.values():
                for value in state.values():
                    value.zero_()
        self.study = r["replayStudy"]
        self.plays = self.study.setdefault("playStudy", dict(
            since=r["updates"], examples=0, **dict.fromkeys(COUNTERS, 0)))
        # Keep only a small, anonymous panel of held-out starts in memory.
        # Both drivers see the same cases throughout a session. No replay
        # trajectory is saved in the checkpoint or used as a training path.
        self.execution_cases = {size: [] for size in (1, 2, 3)}
        self.tested_games = 0
        self.baseline = None
        if self.study["epoch"] == 1 and self.study["replayPct"] < 100:
            # A previously qualified blend resumes after the entire first
            # pass, even if the trainer restarts in the middle of the library.
            self.study["resumeReplayPct"] = self.study["replayPct"]
            self.study["replayPct"] = 100
        self.pace = deque()
        self.study.pop("filesPerSecond", None)
        self.study.pop("examplesPerSecond", None)
        self.reader = None
        self.cursor = saved["cursor"] if saved else None
        self.seen = set()
        self.fingerprints = bytearray()
        self.checks = deque(maxlen=WINDOW)
        self.passes = 2
        self.last_score = None
        self.epoch_start = 0
        if saved:
            if (saved.get("version") != 1 or saved["waves"] != r["replayWaves"] or
                    (self.cursor or {}).get("index", 0) != self.study["index"]):
                raise ValueError("Invalid replay study checkpoint")
            self.fingerprints.extend(saved["keys"].numpy().tobytes())
            self.seen = {self.fingerprints[i:i+32].hex() for i in range(0, len(self.fingerprints), 32)}
            self.checks.extend(saved["checks"])
            self.passes = saved["passes"]
            self.last_score = saved["lastScore"]
            self.epoch_start = saved["epochStart"]
        if "controlValidationSince" not in self.study:
            # Retain older rolling counts. Start the extra comparison on
            # fresh games and never compare a new score to the old scale.
            self.study["controlValidationSince"] = self.study["validation"]
            self.last_score = None
            for key in CHECKS[4:]:
                self.study[key] = None
        self.learner = Imitation(training.model, saved and saved["imitation"])

    def state(self, waves):
        return dict(version=1, waves=waves, cursor=self.cursor, epochStart=self.epoch_start,
                    keys=torch.from_numpy(np.frombuffer(self.fingerprints, np.uint8).copy()),
                    checks=list(self.checks), passes=self.passes, lastScore=self.last_score,
                    imitation=self.learner.state())

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def due(self, r):
        if self.study["epoch"] == 1:
            return True
        if "resumeReplayPct" in self.study:
            # Require fresh tests in the restored mix before reducing it.
            self.study.update(replayPct=self.study.pop("resumeReplayPct"), stageSince=r["updates"])
        pct = next_share(self.study, r["strengthHistory"])
        if pct != self.study["replayPct"]:
            self.study.update(replayPct=pct, stageSince=r["updates"])
        # Count physical waves, including rejected PPO updates, for scheduling.
        i = r["waves"]
        return (i+1)*pct//100 != i*pct//100

    def validate(self, frames, source):
        counts = []
        for batch in lessons(frames, source, self.learner.device):
            normal = self.learner.evaluate(batch)
            known_controls(batch.x)
            available = self.learner.evaluate(batch)
            mask_history(batch.x, 0.)
            counts.append(normal+self.learner.evaluate(batch)+available)
            del batch
        self.checks.append(np.sum(counts, axis=0).tolist())
        s = self.study
        s["validation"] += 1
        for i, key in enumerate(CHECKS):
            s[key] = scores([row[i] for row in self.checks if i < len(row)])
        if (s["validation"]-s["controlValidationSince"]) % WINDOW == 0 and all(s[k] for k in CHECKS):
            # A gain that relies on a replay-only missing input should
            # never buy extra optimization passes by itself.
            value = (min(s["heldOut"]["score"], s["knownControls"]["score"])+s["noHistory"]["score"])*.5
            if self.last_score is not None:
                # A weak new block warrants less reuse of the same games.
                # Favor a second pass only if fresh, disjoint data still improves.
                self.passes = 2 if value > self.last_score+.15 else 1
            self.last_score = value
        self.collect_case(frames)

    def collect_case(self, frames):
        from league_replay_execution import cases
        group = self.execution_cases[int(frames[0, 1])]
        if self.tested_games >= 64:
            return
        self.tested_games += 1
        if len(group) >= 4:
            return
        try:
            options = cases(frames)
        except (ValueError, ArithmeticError, IndexError):
            # A missing or ambiguous diagnostic scene must not interrupt a
            # successfully decoded held-out game.
            return
        if options:
            # One start per game, balancing colors where possible.
            group.append(next((c for c in options if c.slot % 2 == len(group) % 2), options[0]))

    def panel(self):
        cases = [c for group in self.execution_cases.values() for c in group]
        return cases if len(cases) == 12 or self.tested_games >= 64 else []

    def starting_driver(self):
        from competitive_checks import driver
        from gpu_moves import freeze
        if self.baseline is None:
            # Never borrow a movement library from today's learner. The
            # original pre-study checkpoint is intentionally kept frozen.
            path = self.home / "competitive" / "league" / "training.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            r, state = saved["report"], saved["learner"]
            if (r["updates"] != self.study["since"] or any(
                    not torch.equal(v.cpu(), state["model"][k])
                    for k, v in self.learner.original.state_dict().items())):
                raise ValueError("Original driver does not match the replay study")
            self.baseline = driver(dict(model=state["model"], moves=freeze(state["movement"]),
                                        precision=r.get("precision", False)))
        return self.baseline

    def step(self, training):
        s = self.study
        if self.reader is None:
            self.reader = decoded(self.home, self.cursor, self.seen, self.workers)
        games = []
        examples = 0
        # Commit all seats of a game together. Limit consecutive skipped entries
        # so pause, validation and error handling remain responsive.
        for _ in range(16):
            if training.stopped():
                break
            item = next(self.reader, None)
            if item is None:
                self.close()
                if s["trained"] <= self.epoch_start:
                    raise RuntimeError("No usable training games in replay sources")
                self.epoch_start = s["trained"]
                self.seen.clear()
                self.fingerprints.clear()
                self.cursor = None
                s.update(epoch=s["epoch"]+1, index=0)
                break
            self.cursor, key, source, frames = item
            s.update(index=self.cursor["index"], total=self.cursor["total"])
            if key in self.seen:
                s["duplicates"] += 1
                continue
            if frames is None:
                s["skipped"] += 1
                continue
            self.seen.add(key)
            self.fingerprints.extend(bytes.fromhex(key))
            if held_out(key):
                self.validate(frames, source)
                continue
            size = int(frames[0, 1])
            count = len(frames)*size*2
            games.append((frames, source))
            s["bySource"][source] += 1
            s["byMode"][str(size)] += 1
            s["trained"] += 1
            s["frames"] += len(frames)
            s["examples"] += count
            examples += count
            if len(games) == 3 or examples >= MAX_ROWS:
                break
        if not games:
            return
        # One replay wave contains many Adam steps. Taper their rate once
        # the initial imitation fit stabilizes. Keep the two optimizers
        # independent when match updates rejoin the schedule.
        scale = min(1., (400/s["trained"])**.5)
        cap = {100: .00025, 75: .00004, 40: .000012, 10: .000004}
        lr = min(cap[s.get("resumeReplayPct", s["replayPct"])], max(.000004, .00025*scale))
        for group in self.learner.optimizer.param_groups:
            group["lr"] = lr
        pending = []
        counts = torch.zeros(len(COUNTERS), dtype=torch.long, device=self.learner.device)
        for frames, source in games:
            for batch in lessons(frames, source, self.learner.device):
                # Already cropped to nonoverlapping rows. Count exactly once
                # regardless of Adam passes, long overtime or CUDA padding.
                counts += batch.play[:, :len(COUNTERS)].sum(0).long()
                if pending and sum(len(a.x) for a in pending)+len(batch.x) > MAX_ROWS:
                    s["batches"] += self.learner.fit(combine(pending), self.passes)
                    pending.clear()
                pending.append(batch)
        if pending:
            s["batches"] += self.learner.fit(combine(pending), self.passes)
        s["passes"] += len(games)*self.passes
        self.learner.update_candidate()
        self.plays["examples"] += examples
        for name, amount in zip(COUNTERS, counts.tolist(), strict=True):
            self.plays[name] += amount
        training.model.steps += 1
        for k in ("updates", "waves", "replayWaves"):
            training.report[k] += 1
        self.measure(monotonic())

    def measure(self, now):
        """Include reads, tests, saves and mixed practice in elapsed wall time."""
        s = self.study
        if self.pace and self.pace[-1][1] >= s["index"]:
            self.pace.clear()
            s.pop("filesPerSecond", None)
            s.pop("examplesPerSecond", None)
        self.pace.append((now, s["index"], s["examples"]))
        while len(self.pace) > 1 and now-self.pace[1][0] >= 120:
            self.pace.popleft()
        start, index, count = self.pace[0]
        if now-start >= 15:
            s.update(filesPerSecond=round((s["index"]-index)/(now-start), 3),
                     examplesPerSecond=round((s["examples"]-count)/(now-start)))
