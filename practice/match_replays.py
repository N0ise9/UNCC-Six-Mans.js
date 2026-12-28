"""Weak tactical demonstrations from anonymous high-level replay windows.

Inputs include the current observation and that car's history within the clip.
Subsequent movement, possession and ball flight provide evidence for a label.
The optional archive stream is demand-driven and cannot hold up simulation.
"""
from dataclasses import replace
import json
from math import dist, hypot
import os
from pathlib import Path
from queue import Empty, Queue
from random import Random
import subprocess
from threading import Thread
from time import monotonic

from arena import Frame
from match_context import Context
from match_choices import recorded_choice
from match_policy import goal_lane
from neural_data import REPLAY_WEIGHTS, _car, _scenes, _snapshot
from neural_kickoff import kickoff_role


def _contact(window, seat):
    """Require an isolated impulse on this car. Reject ambiguous 50s and bounces."""
    for i, (a, b) in enumerate(zip(window, window[1:]), 1):
        av, bv = a["ballVelocity"], b["ballVelocity"]
        if dist(av, bv) < 420:
            continue
        # Wall/floor bounces often have a nearby car but no player contact.
        if any(abs(row["ball"][0]) > 3950 or abs(row["ball"][1]) > 4970 for row in (a, b)):
            continue
        if min(a["ball"][2], b["ball"][2]) < 160 and av[2] < -220 < bv[2] and dist(av[:2], bv[:2]) < 350:
            continue
        near = [min(dist(r["cars"][j]["p"], r["ball"]) for r in (a, b))
                for j in range(len(a["cars"]))]
        if near[seat] <= 260 and all(gap > 320 for j, gap in enumerate(near) if j != seat):
            return i
    return None


def _skill(frame, window, follow=()):
    me = frame.me
    seat, d = me.id, me.direction
    last = window[-1]
    end = last["cars"][seat]
    mates = [c for c in frame.others if c.team == me.team]
    enemies = [c for c in frame.others if c.team != me.team]
    ball, finish = frame.ball, last["ball"]
    gap = dist(me.pos, ball)
    closing = gap - dist(end["p"], ball)  # Did the car move, or just the ball?
    if frame.kickoff:
        return "kickoff" if closing > 150 and kickoff_role(frame) == 0 else None
    hit = _contact(window, seat)
    if hit is not None:
        release = window[hit]
        pos, vel = release["ball"], release["ballVelocity"]
        if (goal_lane(frame, 1 - me.team) and vel[1] * d > 0
                and not goal_lane(replace(frame, ball=finish, velocity=last["ballVelocity"]), 1 - me.team)):
            return "save"
        if goal_lane(replace(frame, ball=pos, velocity=vel), me.team) and (finish[1] - pos[1]) * d > 180:
            if pos[2] > 340:
                return "aerial"
            return "power_shot" if hypot(*vel) >= 2300 else "ground"
        # Require actual separation and a teammate meeting the released
        # ball before an opponent. Direction alone is a weak pass indicator.
        for row in (*window[hit + 1:], *follow):
            if min(dist(row["cars"][c.id]["p"], row["ball"]) for c in enemies) < 350:
                break
            if dist(row["ballVelocity"], vel) > 950:
                break
            if dist(pos, row["ball"]) > 400 and any(
                    dist(row["cars"][c.id]["p"], row["ball"]) < 290
                    and dist(release["cars"][c.id]["p"], pos) > 550 for c in mates):
                return "pass_play"
        if (pos[1] * d < -3100 and abs(pos[0]) > 1800
                and (finish[1] - pos[1]) * d > 350 and vel[1] * d > 900):
            return "corner_clear"
    if (dist(end["p"], finish) < 220 and dist(end["v"], last["ballVelocity"]) < 520
            and dist(end["p"], me.pos) > 110):
        if gap > 330 and (frame.velocity[2] < -250 or dist(frame.velocity, me.vel) > 900):
            return "catch"
        if gap < 260:
            return "ground_dribble" if end["p"][2] < 55 and finish[2] > 112 else "control"
    if me.pos[2] > 180 and end["p"][2] < 32 and abs(end["v"][2]) < 140:
        return "recovery"
    # An actual evasion needs both a collision course and departure from
    # that course. Nearby fast traffic by itself is insufficient.
    for rival in enemies:
        if hypot(*rival.vel) <= 2000 or dist(me.pos, rival.pos) > 950:
            continue
        for tick, row in enumerate(window[1:4], 1):
            own = tuple(x + tick * v / 8 for x, v in zip(me.pos, me.vel))
            other = tuple(x + tick * v / 8 for x, v in zip(rival.pos, rival.vel))
            if (dist(own, other) < 110 and dist(row["cars"][rival.id]["p"], other) < 120
                    and dist(row["cars"][seat]["p"], own) > 130
                    and dist(row["cars"][seat]["p"], row["cars"][rival.id]["p"]) > 180):
                return "avoid_demo"
    middle = window[len(window) // 2]
    approach = middle["cars"][seat]["p"]
    if (hit is None and 380 < dist(approach, middle["ball"]) < 1100
            and gap - dist(approach, ball) > 180 and dist(end["p"], middle["ball"]) > dist(approach, middle["ball"]) + 140
            and any(dist(middle["cars"][c.id]["p"], middle["ball"]) < 460 for c in enemies)
            and (end["p"][1] - approach[1]) * d < -80):
        return "fake_challenge"
    if closing > 180 and dist(end["p"], finish) < gap:
        if abs(end["p"][0]) > 3950 and end["p"][2] > 180:
            return "wall"
        if end["p"][2] > 300 and finish[2] > 280 and end["p"][2] - me.pos[2] > 140:
            if me.pos[2] > 210:
                return "air_control"
            return "fast_aerial" if end["v"][2] > 950 else "aerial"
    if any(dist(row["cars"][seat]["p"], row["ball"]) < 480 and
           any(dist(row["cars"][c.id]["p"], row["ball"]) < 480 for c in enemies)
           for row in window[1:]) and closing > 160:
        return "challenge"
    # A measured pickup is evidence of a route. Pad timers aren't present
    # in these recordings, so leave the observation's pad state unknown.
    gain = max(b["cars"][seat]["boost"] - a["cars"][seat]["boost"]
               for a, b in zip(window, window[1:]))
    if gain > 7 and me.boost < 65:
        return "small_pads" if gain <= 13 else "boost"
    home = (0, -5120 * d, 17)
    returning = dist(me.pos, home) - dist(end["p"], home) > 290
    if returning and (d * frame.velocity[1] < -700 or ball[1] * d < -1850):
        return "defense"
    if (any(dist(c.pos, ball) + 450 < gap for c in mates)
            and (finish[1] - end["p"][1]) * d > 450
            and (returning or closing > 220) and dist(end["p"], finish) > 1100):
        return "positioning"
    if closing > 560 and dist(end["p"], finish) < gap - 400 and all(dist(c.pos, ball) >= gap for c in mates):
        return "speed" if hypot(*end["v"]) > 2020 else "pathing"
    return None


def _lessons(clips):
    """Sample every sixth frame, retaining all preceding observations at 8 Hz."""
    for clip in clips:
        scenes = _scenes(clip)
        if not scenes:
            continue
        # Replay clips have no identities or continuous clock across boundaries.
        # Keep each car's view isolated and never interpolate across a gap.
        contexts = [Context() for _ in scenes[0]["cars"]]
        last = (len(scenes) - 6) // 6 * 6
        for i in range(last + 1):
            scene = scenes[i]
            cars = tuple(_car(j, row) for j, row in enumerate(scene["cars"]))
            ball, velocity = tuple(scene["ball"]), tuple(scene["ballVelocity"])
            kickoff = hypot(*ball[:2]) < 1 and hypot(*velocity) < 5 and all(
                c.direction * c.pos[1] < -1900 for c in cars)
            for j, car in enumerate(cars):
                frame = Frame(i / 8, car, cars[:j] + cars[j + 1:], ball, velocity,
                              kickoff=kickoff, spin=tuple(scene["ballSpin"]))
                if i % 6:
                    contexts[j].prime(frame)
                    continue
                # Encode before examining the outcome. Even an unlabeled
                # decision must update this car's memory in exactly the same way.
                features = contexts[j].observe(frame)
                label = _skill(frame, scenes[i:i + 8], scenes[i + 8:i + 20])
                # Apply the same legal-choice mask as the PPO update before
                # counting a lesson. Never credit a discarded candidate.
                if label and recorded_choice(frame, features, label) is not None:
                    yield frame, label, scene["source"], features


class ReplayLessons:
    """A shuffled, bounded cache plus at most one fresh recording per batch."""

    def __init__(self, home, state=None):
        self.home = Path(home)
        self.state = dict.fromkeys(("used", "pro", "ssl", "elite", "scanned", "accepted",
                                    "archiveUsed", "held", "passes", "offset"), 0)
        self.state.update(cursor=None)
        if state:
            self.state.update(state)
        snapshot = _snapshot(self.home / "neural-replays.json")
        self.cache = list(_lessons(snapshot[1]["train"])) if snapshot else []
        Random(41591).shuffle(self.cache)
        self._proc = self._thread = None
        self._cooldown = 0
        self._status = "offline"

    def metrics(self):
        archive = "archive " + self._status
        return {k: v for k, v in self.state.items() if k not in ("offset", "cursor")} | {
            "available": len(self.cache),
            "source": ("Local replay cache + " if self.cache else "") + archive,
        }

    def close(self):
        if self._proc is not None:
            proc, self._proc = self._proc, None
            try:
                proc.stdin.close()
                proc.wait(timeout=1)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait(timeout=2)
            if self._thread:
                self._thread.join(timeout=1)
            proc.stdout.close()
        self._thread = None
        self._status = "offline"

    def _request(self):
        # One request in flight, no backlog on pause. Never advance an
        # archive checkpoint for prefetched examples we did not consume.
        output = self._proc.stdout
        queue = self._reply = Queue(maxsize=1)

        def read():
            try:
                raw = output.readline(1_000_000)
                queue.put(json.loads(raw) if raw.endswith(b"\n") else None)
            except (OSError, ValueError, RecursionError):
                queue.put(None)

        self._proc.stdin.write(b"next\n")
        self._proc.stdin.flush()
        self._deadline = monotonic() + 90  # includes indexing a large ZIP
        self._thread = Thread(target=read, daemon=True)
        self._thread.start()

    def _archive(self):
        if monotonic() < self._cooldown:
            return []
        if self._proc is None:
            bot = (self.home / "bot-home.txt").read_text(encoding="utf-8-sig").strip()
            if not bot or not (Path(bot) / "Replay Training").is_dir():
                raise OSError("No local replay folder")
            script = Path(__file__).resolve().parents[1] / "scripts" / "match-replays.mjs"
            position = json.dumps({k: self.state[k] for k in ("cursor", "passes")})
            self._proc = subprocess.Popen(
                ["node", str(script), bot, position], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={k: v for k, v in os.environ.items() if k.upper() in
                     {"PATH", "SYSTEMROOT", "TEMP", "TMP", "LOCALAPPDATA", "USERPROFILE"}})
            self._status = "opening"
            self._request()
            return []
        try:
            row = self._reply.get_nowait()
        except Empty:
            if monotonic() > self._deadline:
                raise TimeoutError
            return []
        if not isinstance(row, dict):
            raise OSError("Archive stopped")
        if row.get("done"):
            if self.state["cursor"]:
                self.state.update(cursor=None, passes=self.state["passes"] + 1)
            else:
                self._cooldown = monotonic() + 60
            self.close()
            return []
        held = bool(row.get("held"))
        lessons = [] if held else list(_lessons(row.get("clips", [])))
        self._request()
        self._status = "streaming"
        self.state["cursor"] = row["cursor"]
        self.state["scanned"] += 1
        self.state["held"] += int(held)
        self.state["accepted"] += int(bool(lessons))
        return lessons

    def batch(self, generation, limit=128):
        """Return weighted tactical examples with their causal observations."""
        if limit <= 0:
            return []
        try:
            rows = self._archive()
        except (OSError, ValueError, subprocess.SubprocessError):
            self.close()
            self._cooldown = monotonic() + 60
            rows = []
        if len(rows) > limit:
            rows = Random(generation).sample(rows, limit)
        self.state["archiveUsed"] += len(rows)
        if self.cache:
            start = self.state["offset"]
            n = min(limit - len(rows), len(self.cache))
            rows.extend(self.cache[(start + i) % len(self.cache)] for i in range(n))
            self.state["offset"] = (start + n) % len(self.cache)
        self.state["used"] += len(rows)
        examples = []
        for frame, skill, source, *context in rows:
            self.state[source] += 1
            examples.append((frame, skill, REPLAY_WEIGHTS[source], *context))
        return examples
