"""Bounded, resumable replay stream. Only the trainer acknowledges examples."""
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

from neural_data import REPLAY_WEIGHTS, _compile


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
                any(c["source"] != source or c["size"] != clips[0]["size"] for c in clips)):
            raise ValueError("Malformed replay group")
        _, rows = _compile(clips, weighted=kind == "train")
        if rows is None:
            record["kind"] = "invalid"
        else:
            record.update(source=source, data=rows)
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
    """Keep one active game. A checkpoint can land midway through its rows."""
    def __init__(self, home, state=None):
        self.home = home
        self.state = state or fresh_pass()
        self.phase = "complete" if self.state["complete"] else "starting"
        self.next_start = 0.
        self.job = self.active = None
        self.positions = np.empty(0, dtype=np.int64)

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
        self.out, self.stop = ctx.Queue(maxsize=4), ctx.RawValue("b", 0)
        resume = {"cursor": self.state["cursor"], "pass": self.state["passNumber"]}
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
        if self.active is not None:
            return
        if self.job is None:
            if monotonic() >= self.next_start:
                self.start()
            return
        # Keep a run of invalid files from delaying simulation.
        for _ in range(24):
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
                self.state["complete"] = True
                self.phase = "complete"
                self.next_start = monotonic() + 120
                return
            self.receive(record, agent, device)
            if self.active is not None:
                return

    @torch.no_grad()
    def receive(self, record, agent, device):
        kind, state = record["kind"], self.state
        if kind == "start":
            state["eligible"] = record["eligible"]
            self.phase = "learning"
            return
        cursor = record["cursor"]
        if kind == "train":
            pending = state["pending"]
            self.offset = pending["offset"] if pending and pending["cursor"] == cursor else 0
            if not 0 <= self.offset < len(record["data"][0]):
                self.offset = 0
            self.active = record
            return
        if kind == "held":
            # Test this game once with no backward pass, replay buffer, or
            # influence on promotion. The frozen assessment remains separate.
            x, y, _ = record["data"]
            actual = torch.as_tensor(y, device=device)
            known = actual >= 0
            predicted = agent.action_logits(torch.as_tensor(x, device=device)).argmax(-1)
            correct, total = torch.stack((((predicted == actual) & known).sum(), known.sum())).tolist()
            state["heldCorrect"] += correct
            state["heldControls"] += total
            state["heldRows"] += len(x)
        elif kind not in ("duplicates", "unmatched", "invalid"):
            raise ValueError("Unknown library record")
        state[kind] += 1
        state.update(cursor=cursor, pending=None, scanned=state["scanned"] + 1)

    def mix(self, sample, n):
        """Keep at least half of each minibatch for the mixed-mode cache."""
        if self.active is None:
            return sample
        rows = self.active["data"]
        left = len(rows[0]) - self.offset
        if sample is None:
            self.positions = np.arange(min(n, left))
            return tuple(col[self.offset:self.offset + len(self.positions)] for col in rows)
        self.positions = np.arange(n).reshape(-1, 128)[:, :64].flatten()[:left]
        for col, incoming in zip(sample, rows, strict=True):
            col[self.positions] = incoming[self.offset:self.offset + len(self.positions)]
        return sample

    def accept(self, imitated):
        """PPO can stop early. Only count rows in completed optimizer steps."""
        if self.active is None:
            return
        used = int(np.searchsorted(self.positions, imitated))
        self.positions = np.empty(0, dtype=np.int64)
        self.offset += used
        state = self.state
        state["rows"] += used
        cursor = self.active["cursor"]
        if self.offset < len(self.active["data"][0]):
            state["pending"] = dict(cursor=cursor, offset=self.offset)
            return
        state[self.active["source"]] += 1
        state.update(trained=state["trained"] + 1, scanned=state["scanned"] + 1, cursor=cursor, pending=None)
        self.active = None
