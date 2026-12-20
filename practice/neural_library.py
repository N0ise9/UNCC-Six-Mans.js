"""Bounded, resumable replay stream. Only the trainer acknowledges examples."""
from collections import deque
import json
import multiprocessing
from pathlib import Path
from queue import Empty, Full
import subprocess
from threading import Thread
from time import monotonic, sleep

import numpy as np
import psutil
import torch

from neural_data import REPLAY_WEIGHTS, _compile, _scenes
from neural_pro_replay import KINDS, SOURCES, extract


def fresh_pass(number=1):
    return dict(passNumber=number, cursor=None, pending=None, complete=False,
                scanned=0, eligible=0, trained=0, held=0, duplicates=0, unmatched=0,
                invalid=0, rows=0, pro=0, ssl=0, elite=0, heldRows=0, heldCorrect=0, heldControls=0)


def compile_record(record):
    kind = record["kind"]
    if kind in ("train", "held"):
        clips = record.pop("clips")
        source = clips[0]["source"]
        if (source not in REPLAY_WEIGHTS or len(clips) > 32 or
                sum(len(c["frames"]) for c in clips) > 32 * 8 or
                any(c["source"] != source or c["size"] != clips[0]["size"] for c in clips)):
            raise ValueError("Malformed replay group")
        cursor = record.get("cursor", {})
        sequence = cursor.get("sampling") == 2
        _, rows = _compile(clips, weighted=kind == "train", same_game=sequence)
        if rows is None:
            record["kind"] = "invalid"
        else:
            if sequence and kind == "train":
                # Mix periods only after computing all causal observations,
                # so consecutive optimizer batches span more than one play.
                # A restart must reproduce this exact row order.
                order = np.random.default_rng(cursor["seen"]).permutation(len(rows[0]))
                rows = tuple(column[order] for column in rows)
            record.update(source=source, data=rows)
            if kind == "train" and source in SOURCES:
                record["pro_cases"] = extract(clips, _scenes, one_match=True)[clips[0]["size"]]
    return record


def _feed(home, resume, out, stop):
    """Decode and build observations away from the CUDA owner and game."""
    if psutil.WINDOWS:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    script = Path(__file__).resolve().parent.parent / "scripts" / "practice-library.mjs"
    parent = multiprocessing.parent_process()
    reader = subprocess.Popen(["node", str(script), str(home), json.dumps(resume)],
                              stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    def watch():
        # readline can be waiting on a drive or the database when paused.
        while reader.poll() is None:
            if stop.value or not parent.is_alive():
                reader.terminate()
                break
            sleep(.25)

    Thread(target=watch, daemon=True).start()
    try:
        while not stop.value and parent.is_alive():
            line = reader.stdout.readline(1_100_000)
            if not line or not line.endswith(b"\n"):
                if not stop.value and (line or reader.wait(timeout=5)):
                    raise RuntimeError("Incomplete replay stream")
                return
            message = compile_record(json.loads(line))
            while not stop.value and parent.is_alive():
                try:
                    out.put(message, timeout=.25)
                    break
                except Full:
                    continue
    finally:
        reader.stdout.close()
        if reader.poll() is None:
            reader.terminate()
        reader.wait(timeout=5)
        if stop.value or not parent.is_alive():
            out.cancel_join_thread()


class Library:
    """Stage several matches, acknowledging only the contiguous consumed prefix."""
    MAX_RECORDS = 16
    TARGET_ROWS = 2304  # 36 replay minibatches at 64 fresh rows apiece.

    def __init__(self, home, state=None):
        self.home = home
        self.state = state or fresh_pass()
        self.phase = "complete" if self.state["complete"] else "starting"
        self.next_start = 0.
        self.job = None
        self.buffer = deque()
        self.offset = 0
        self.ending = False
        self.positions = np.empty(0, dtype=np.int64)
        self.pro = {(size, kind, source): deque(maxlen=48)
                    for size in (1, 2, 3) for kind in KINDS for source in SOURCES}
        self.pro_version = 0

    def pro_starts(self):
        return {size: tuple(case for kind in KINDS for source in SOURCES
                            for case in self.pro[size, kind, source])
                for size in (1, 2, 3)}

    @property
    def active(self):
        return self.buffer[0] if self.buffer else None

    def metrics(self):
        data = {k: v for k, v in self.state.items() if k not in ("cursor", "pending", "complete", "passNumber")}
        data.update(phase=self.phase)
        data["pass"] = self.state["passNumber"]
        return data

    def start(self):
        if self.state["complete"]:
            self.state = fresh_pass(self.state["passNumber"] + 1)
        self.phase = "starting"
        ctx = multiprocessing.get_context("spawn")
        # A worker may exit abruptly during decoding. A one-way stop flag
        # must never wait for an acknowledgement from a dead event waiter.
        self.out, self.stop = ctx.Queue(maxsize=8), ctx.RawValue("b", 0)
        resume = {"cursor": self.state["cursor"], "pass": self.state["passNumber"]}
        pending = self.state.get("pending")
        if pending and "sampling" not in pending["cursor"]:
            resume["legacyCursor"] = pending["cursor"]
        self.job = ctx.Process(target=_feed, args=(self.home, resume, self.out, self.stop), daemon=True)
        self.job.start()

    def close(self):
        if self.job is not None:
            self.stop.value = 1
            self.job.join(timeout=2)
            if self.job.is_alive():
                self.job.terminate()
                self.job.join(timeout=2)
            self.out.close()
            self.job.close()
            self.job = None

    def refresh(self, agent, device):
        if self.job is None:
            if not self.buffer and monotonic() >= self.next_start:
                self.start()
            return
        # Stop at a bounded amount of work even for an all-held or damaged
        # stretch of an archive. Never wait for another game to fill a batch.
        available = sum(len(r["data"][0]) for r in self.buffer if r["kind"] == "train") - self.offset
        for _ in range(self.MAX_RECORDS - len(self.buffer)):
            if available >= self.TARGET_ROWS:
                break
            try:
                record = self.out.get_nowait()
            except Empty:
                if not self.job.is_alive():
                    print(f"Library worker stopped ({self.job.exitcode}). Retrying the saved position.", flush=True)
                    self.close()
                    self.phase = "retrying"
                    self.next_start = monotonic() + 15
                return
            if record["kind"] == "end":
                self.close()
                self.ending = True
                self._advance()
                return
            self.receive(record, agent, device)
            if record["kind"] == "train":
                available += len(record["data"][0])

    @torch.no_grad()
    def receive(self, record, agent, device):
        kind, state = record["kind"], self.state
        if kind == "start":
            state["eligible"] = record["eligible"]
            self.phase = "learning"
            return
        if kind == "held":
            # Test this game once with no backward pass, replay buffer, or
            # influence on promotion. The frozen assessment remains separate.
            x, y, _ = record["data"]
            actual = torch.as_tensor(y, device=device)
            known = actual >= 0
            predicted = agent.action_logits(torch.as_tensor(x, device=device)).argmax(-1)
            correct, total = torch.stack((((predicted == actual) & known).sum(), known.sum())).tolist()
            # Retain only the score while earlier training rows are pending.
            record = dict(kind=kind, cursor=record["cursor"], heldCorrect=correct,
                          heldControls=total, heldRows=len(x))
        elif kind not in ("train", "duplicates", "unmatched", "invalid"):
            raise ValueError("Unknown library record")
        if kind == "train":
            for case in record.pop("pro_cases", ()):
                pool = self.pro[len(case.scene["cars"])//2, case.kind, case.scene["source"]]
                if case not in pool:
                    pool.append(case)
                    self.pro_version += 1
        if not self.buffer and kind == "train":
            pending = state["pending"]
            if pending and pending["cursor"] == record["cursor"] and 0 <= pending["offset"] < len(record["data"][0]):
                self.offset = pending["offset"]
        self.buffer.append(record)
        self._advance()

    def _advance(self):
        # A held or skipped record between training games cannot move the
        # restart cursor beyond a partially consumed game.
        state = self.state
        while self.buffer and self.active["kind"] != "train":
            record = self.buffer.popleft()
            if record["kind"] == "held":
                for key in ("heldCorrect", "heldControls", "heldRows"):
                    state[key] += record[key]
            state[record["kind"]] += 1
            state.update(cursor=record["cursor"], pending=None, scanned=state["scanned"] + 1)
        if not self.buffer and self.ending:
            self.ending = False
            state["complete"] = True
            self.phase = "complete"
            self.next_start = monotonic() + 120

    def mix(self, sample, n):
        """Keep at least half of each minibatch for the mixed-mode cache."""
        if not self.buffer:
            return sample
        slots = np.arange(n)
        cached = sample is not None
        if cached:
            slots = slots[slots % 128 < 64]
        else:
            sample = tuple(np.empty((n, *col.shape[1:]), dtype=col.dtype) for col in self.active["data"])
        count = 0
        for record in self.buffer:
            if record["kind"] != "train":
                continue
            offset = self.offset if record is self.active else 0
            take = min(len(slots) - count, len(record["data"][0]) - offset)
            dest = slots[count:count + take]
            for col, incoming in zip(sample, record["data"], strict=True):
                col[dest] = incoming[offset:offset + take]
            count += take
            if count == len(slots):
                break
        self.positions = slots[:count]
        return sample if cached else tuple(col[:count] for col in sample)

    def accept(self, imitated):
        """PPO can stop early. Only count rows in completed optimizer steps."""
        if self.active is None:
            return
        used = int(np.searchsorted(self.positions, imitated))
        self.positions = np.empty(0, dtype=np.int64)
        state = self.state
        state["rows"] += used
        games = 0
        while used:
            record = self.active
            games += 1
            left = len(record["data"][0]) - self.offset
            if used < left:
                self.offset += used
                state["pending"] = dict(cursor=record["cursor"], offset=self.offset)
                break
            used -= left
            self.offset = 0
            self.buffer.popleft()
            state[record["source"]] += 1
            state.update(trained=state["trained"] + 1, scanned=state["scanned"] + 1,
                         cursor=record["cursor"], pending=None)
            self._advance()
        if games > 1:
            state["multiGenerations"] = state.get("multiGenerations", 0) + 1
            state["maxGames"] = max(games, state.get("maxGames", 0))
